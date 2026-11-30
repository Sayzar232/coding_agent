import json
from typing import Any

# ai history types: user_text, model_text, function_call, function_output,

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


def format_to_gemini(history: list | ChatHistory):
    """Convert ChatHistory items to Gemini Interactions input steps."""
    items = history.history if isinstance(history, ChatHistory) else history
    gemini_history = []

    def text_parts(content: Any, accepted_types: set[str]) -> list[dict[str, str]]:
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if not isinstance(content, list):
            return []

        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in accepted_types and isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})
        return parts

    for item in items:
        if not isinstance(item, dict) and hasattr(item, "model_dump"):
            item = item.model_dump(mode="json", exclude_none=True)
        if not isinstance(item, dict):
            raise TypeError("History items must be dictionaries or Gemini step objects")

        item_type = item.get("type")
        role = item.get("role")

        # Keep native Gemini steps as they were returned by the API.
        if item_type in {"user_input", "model_output", "text", "thought", "function_result"}:
            gemini_history.append(item)
        elif item_type == "user" or role == "user":
            content = text_parts(item.get("content", ""), {"input_text", "text"})
            if content:
                gemini_history.append({"type": "user_input", "content": content})
        elif item_type == "assistant" or role == "assistant":
            content = text_parts(item.get("content", ""), {"output_text", "text"})
            if content:
                gemini_history.append({"type": "text", "text": "".join(part["text"] for part in content)})
        elif item_type == "tool_call":
            gemini_history.append({
                "type": "function_call",
                "id": item.get("call_id") or item.get("id"),
                "name": item["name"],
                "arguments": item.get("arguments", {}),
            })
        elif item_type == "function_call":
            gemini_history.append(item)
        elif item_type in {"tool_call_result", "function_call_output"}:
            gemini_history.append({
                "type": "function_result",
                "call_id": item.get("call_id"),
                "name": item.get("name", ""),
                "result": text_parts(item.get("output", ""), {"text", "output_text"}),
            })
        else:
            raise ValueError(f"Unsupported history item format: {item_type or role!r}")

    return gemini_history
