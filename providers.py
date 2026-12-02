import json

from google import genai
from google.genai import types
from openai import BadRequestError, Client
from openai.types.responses import Response
from google.genai.interactions import Interaction
from dataclasses import dataclass, field

from tools import tools
from config import Config
from history import format_to_gemini, format_to_openai
from responses import (
    ResponseOutput,
    FunctionCall,
    Usage
)


class Gemini:
    def __init__(self, config: Config):
        self.config = config
        self.client = genai.Client(api_key=config.api_key)

    def request_chat(self, model: str, history: list) -> ResponseOutput:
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


class OpenAi:
    def __init__(self, config: Config):
        self.config = config
        self.client = Client(api_key=config.api_key, base_url=config.base_url)

    def request_chat(self, model: str, history: list):
        history = format_to_openai(history)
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
