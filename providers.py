import json

from google import genai
from google.genai import types
from openai import BadRequestError, Client
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseUsage,
)
from google.genai.interactions import Interaction
from dataclasses import dataclass, field

from tools import tools
from config import Config
from history import format_to_gemini


class Gemini:
    def __init__(self, config: Config):
        self.config = config
        self.client = genai.Client(api_key=config.api_key)

    def request_chat(self, model: str, history: list) -> Interaction:
        history = format_to_gemini(history)
        try:
            response = self.client.interactions.create(
                model=model,
                input=history,
                tools=tools,
                system_instruction=self.config.system_prompt
            )
        except BadRequestError as e:
            raise
        openai_format = self.format_request(response)
        return openai_format

    @staticmethod
    def format_request(request: Interaction) -> Response:
        """Convert a Gemini Interaction into an OpenAI Responses API object."""
        output = []

        if request.output_text:
            output.append(ResponseOutputMessage(
                id=f"{request.id or 'gemini'}_message",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(
                    text=request.output_text,
                    type="output_text",
                    annotations=[],
                )],
            ))

        gemini_steps = request.steps or []
        for step in gemini_steps:
            if step.type != "function_call":
                continue
            output.append(ResponseFunctionToolCall(
                id=step.id,
                call_id=step.id,
                name=step.name,
                arguments=json.dumps(step.arguments, ensure_ascii=False),
                type="function_call",
                status="completed",
            ))

        gemini_usage = request.usage
        usage = None
        if gemini_usage is not None:
            input_tokens = gemini_usage.total_input_tokens or 0
            output_tokens = gemini_usage.total_output_tokens or 0
            usage = ResponseUsage(
                input_tokens=input_tokens,
                input_tokens_details={"cached_tokens": gemini_usage.total_cached_tokens or 0},
                output_tokens=output_tokens,
                output_tokens_details={"reasoning_tokens": gemini_usage.total_thought_tokens or 0},
                total_tokens=gemini_usage.total_tokens or input_tokens + output_tokens,
            )

        return Response(
            id=request.id or "",
            created_at=0,
            model=request.model or "",
            object="response",
            output=output,
            parallel_tool_calls=False,
            tools=[],
            status="completed",
            usage=usage,
        )


class OpenAi:
    def __init__(self, config: Config):
        self.config = config
        self.client = Client(api_key=config.api_key, base_url=config.base_url)

    def request_chat(self, model: str, history: list):
        try:
            response = self.client.responses.create(
                model=model,
                input=history,
                tools=tools,
                instructions=self.config.system_prompt
            )
        except BadRequestError as e:
            raise
        return response
