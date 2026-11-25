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
from responses import (
    ResponseOutput,
    FunctionCall,
    Usage
)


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
            id=response_id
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

    def format_request(request: Response):
        pass
