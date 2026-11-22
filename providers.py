from google import genai
from google.genai import types
from openai import BadRequestError

from config import API_KEY, SYSTEM_PROMPT
from tools import tools


class Gemini:
    def __init__(self):
        self.client = genai.Client(api_key=API_KEY)

    def request_chat(self, model, history):
        try:
            response = self.client.interactions.create(
                model=model,
                input=history,
                tools=tools,
                system_instruction=SYSTEM_PROMPT
            )
        except BadRequestError as e:
            raise
        return response