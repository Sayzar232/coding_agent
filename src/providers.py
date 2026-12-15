import json
from typing import Any

from google import genai
from google.genai import types
from openai import BadRequestError, Client
from openai.types.responses import Response
from google.genai.interactions import Interaction
from dataclasses import dataclass, field

import src.history as history
from src.tools import tools
from src.config import Config
from src.history import ChatHistory
from src.responses import (
    ResponseOutput,
    FunctionCall,
    Usage
)


class Gemini:
    def __init__(self, config: Config):
        self.config = config
        self.client = genai.Client(api_key=config.api_key)

    def request_chat(self, model: str, history: list) -> ResponseOutput:
        history = self.format_history(history)
        try:
            response = self.client.interactions.create(
                model=model,
                input=history,
                tools=tools,
                system_instruction=self.config.system_prompt
            )
        except BadRequestError as e:
            raise
        right_format = self.format_request(response)
        return right_format

    @staticmethod
    def format_request(request: Interaction) -> Response:
        model = str(request.model)
        message = request.output_text
        response_id = request.id

        usage = Usage(
            input_tokens=request.usage.total_input_tokens,
            cached_input_tokens=request.usage.total_cached_tokens,
            output_tokens=request.usage.total_output_tokens,
            total_tokens=request.usage.total_tokens,
            id=request.id
        )

        function_calls = []
        for step in request.steps:
            if step.type == "function_call":
                call_id = step.id
                name = step.name
                arguments = step.arguments
                function_calls.append(FunctionCall(
                    call_id=call_id,
                    name=name,
                    arguments=arguments,
                    request_id=response_id
                ))

        return ResponseOutput(
            function_calls=function_calls,
            output_text=message,
            model=model,
            usage=usage,
            interactions=request.steps,
            id=response_id
        )

    def format_history(self, history: ChatHistory):
        gemini_history = []
        if not isinstance(history, ChatHistory):
            raise TypeError("Expected a ChatHistory instance")
        items = history.history

        for item in items:
            item_type = item.get("type")
            if item_type == "user":
                gemini_history.append({"type": "user_input", "content": [{"type": "text", "text": item.get("content", "")}]})
            elif item_type == "assistant":
                gemini_history.append({"type": "model_output", "content": [{"type": "text", "text": item.get("content", "")}]})
            elif item_type == "tool_call":
                gemini_history.append({"type": "thought", "signature": "skip_thought_signature_validator"})
                gemini_history.append({
                    "type": "function_call",
                    "id": item.get("call_id"),
                    "name": item.get("name"),
                    "arguments": item.get("arguments", {}),
                })
            elif item_type == "tool_call_result":
                gemini_history.append({
                    "type": "function_result",
                    "call_id": item.get("call_id"),
                    "name": item.get("name", ""),
                    "result": [{"type": "text", "text": item.get("output", "")}],
                })
        return gemini_history


class OpenAi:
    def __init__(self, config: Config):
        self.config = config
        self.client = Client(api_key=config.api_key, base_url=config.base_url)

    def request_chat(self, model: str, history: list):
        history = self.format_history(history)
        try:
            response = self.client.responses.create(
                model=model,
                input=history,
                tools=tools,
                instructions=self.config.system_prompt
            )
        except BadRequestError as e:
            raise
        return self.format_request(response)

    @staticmethod
    def format_request(request: Response) -> ResponseOutput:
        """Convert an OpenAI Responses API result to the common response format."""
        response_usage = request.usage
        input_details = response_usage.input_tokens_details if response_usage else None
        usage = Usage(
            input_tokens=response_usage.input_tokens if response_usage else 0,
            cached_input_tokens=(input_details.cached_tokens if input_details else 0) or 0,
            output_tokens=response_usage.output_tokens if response_usage else 0,
            total_tokens=response_usage.total_tokens if response_usage else 0,
            id=request.id,
        )

        function_calls = []
        for item in request.output:
            if item.type != "function_call":
                continue

            arguments = item.arguments
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            function_calls.append(FunctionCall(
                call_id=item.call_id,
                name=item.name,
                arguments=arguments,
                request_id=request.id,
            ))

        return ResponseOutput(
            function_calls=function_calls,
            output_text=request.output_text or "",
            model=request.model,
            usage=usage,
            provider_response=request,
            interactions=request.output,
            created_at=request.created_at,
            id=request.id,
        )

    def format_history(self, history: list | ChatHistory):
        """Convert ChatHistory items to OpenAI Responses API input items."""
        items = history.history if isinstance(history, ChatHistory) else history
        openai_history = []

        def text_content(content: Any, output: bool = False) -> list[dict[str, str]]:
            text_type = "output_text" if output else "input_text"
            if isinstance(content, str):
                return [{"type": text_type, "text": content}]
            if not isinstance(content, list):
                return []
            result = []
            for part in content:
                if isinstance(part, str):
                    result.append({"type": text_type, "text": part})
                elif isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        result.append({"type": text_type, "text": text})
            return result

        for item in items:
            if not isinstance(item, dict) and hasattr(item, "model_dump"):
                item = item.model_dump(mode="json", exclude_none=True)
            if not isinstance(item, dict):
                raise TypeError("History items must be dictionaries or Gemini step objects")

            item_type = item.get("type")
            role = item.get("role")

            if item_type in {"user", "user_input"} or role == "user":
                content = text_content(item.get("content", ""))
                if content:
                    openai_history.append({"role": "user", "content": content})
            elif item_type in {"assistant", "model_output"} or role == "assistant":
                content = text_content(item.get("content", ""), output=True)
                if content:
                    openai_history.append({"role": "assistant", "content": content})
            elif item_type in {"tool_call", "function_call"}:
                arguments = item.get("arguments", {})
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                openai_history.append({
                    "type": "function_call",
                    "call_id": item.get("call_id") or item.get("id"),
                    "name": item["name"],
                    "arguments": arguments,
                })
            elif item_type in {"tool_call_result", "function_call_output", "function_result"}:
                output = item.get("output", item.get("result", ""))
                if isinstance(output, list):
                    output = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in output
                    )
                elif not isinstance(output, str):
                    output = json.dumps(output)
                openai_history.append({
                    "type": "function_call_output",
                    "call_id": item.get("call_id"),
                    "output": output,
                })
            # Provider-internal reasoning is not conversation content and should
            # not be forwarded as an assistant message to another provider.
            elif item_type in {"reasoning", "thought"}:
                continue
            elif item_type == "text":
                content = text_content(item.get("text", ""), output=True)
                if content:
                    openai_history.append({"role": "assistant", "content": content})
            else:
                raise ValueError(f"Unsupported history item format: {item_type or role!r}")

        return openai_history