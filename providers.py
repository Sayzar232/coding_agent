from google import genai
from google.genai import types
from openai import BadRequestError

from tools import tools


class Gemini:
    def __init__(self, config):
        self.config = config
        self.client = genai.Client(api_key=config.api_key)

    def request_chat(self, model, history):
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