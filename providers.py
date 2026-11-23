from google import genai
from google.genai import types
from openai import BadRequestError, Client
from google.genai.interactions import Interaction

from tools import tools
from config import Config


class Gemini:
    def __init__(self, config: Config):
        self.config = config
        self.client = genai.Client(api_key=config.api_key)

    def request_chat(self, model: str, history: list) -> Interaction:
        try:
            response = self.client.interactions.create(
                model=model,
                input=history,
                tools=tools,
                system_instruction=self.config.system_prompt
            )
        except BadRequestError as e:
            raise
        return response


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