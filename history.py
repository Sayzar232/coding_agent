import json
from typing import Any


class ChatHistory:
    """Build input items in the format expected by the OpenAI Responses API."""

    def __init__(self):
        self.history = []

    def __getitem__(self, key: int | Any):
        return self.history[key]

    def __iter__(self):
        return iter(self.history)

    def add_user_message(self, other: str | Any):
        self.history.append({
            "type": "user",
            "content": other
        })

    def add_assistant_message(self, other: str | Any):
        self.history.append({
            "type": "assistant",
            "content": other
        })

    def add_tool_call(self, tool_id: str | Any, name: str, arguments: dict):
        self.history.append({
            "type": "tool_call",
            "call_id": tool_id,
            "name": name,
            "arguments": arguments,
        })

    def add_tool_call_result(self, tool_id: str | Any, name: str, content: str | Any):
        self.history.append({
            "type": "tool_call_result",
            "call_id": tool_id,
            "name": name,
            "output": content,
        })

    def add(self, item: Any):
        self.history.append(item)

    def extend(self, items: Any):
        self.history.extend(items)