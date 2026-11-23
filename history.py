import json
from typing import Any


class ChatHistoryOpenAi:
    """Build input items in the format expected by the OpenAI Responses API."""

    def __init__(self):
        self.history = []

    def __getitem__(self, key: int | Any):
        return self.history[key]

    def __iter__(self):
        return iter(self.history)

    def add_user_text(self, other: str | Any):
        self.history.append({
            "role": "user",
            "content": [{
                "type": "input_text",
                "text": other,
            }],
        })

    def add_tool_call_output(self, tool_id: str | Any, name: str, content: str | Any):
        # The Responses API associates a tool result with its call_id; the
        # function name is kept in the signature to match ChatHistory's API.
        self.history.append({
            "type": "function_call_output",
            "call_id": tool_id,
            "name": name,
            "output": content,
        })

    def add(self, item: Any):
        self.history.append(item)

    def extend(self, items: Any):
        self.history.extend(items)


class ChatHistory:
    def __init__(self):
        self.history = []

    def __getitem__(self, key: int | Any):
        return self.history[key]

    def __iter__(self):
        return iter(self.history)

    def add_user_text(self, other: str | Any):
        prompt = {
            "type": "user_input",
            "content": [
                {
                    "type": "text",
                    "text": other
                }
            ]
        }
        self.history.append(prompt)

    def add_tool_call_output(self, tool_id: str | Any, name: str, content: str | Any):
        self.history.append(
            {
                "type": "function_result",
                "name": name,
                "call_id": tool_id,
                "result": [
                    {
                        "type": "text",
                        "text": content
                    }
                ]
            }
        )

    def add(self, item: Any):
        self.history.append(item)

    def extend(self, items: Any):
        self.history.extend(items)


def format_to_gemini(history: list):
    """Convert OpenAI Responses API input items to Gemini Interactions items.

    Supports user/assistant messages, function calls, and function results. Items
    already in the Gemini Interactions format are passed through unchanged.
    """
    gemini_history = []

    def text_parts(content: Any, accepted_types: set[str]) -> list[dict[str, str]]:
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if not isinstance(content, list):
            return []

        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            text = part.get("text")
            if part_type in accepted_types and isinstance(text, str):
                parts.append({"type": "text", "text": text})
        return parts

    for item in history:
        if not isinstance(item, dict):
            raise TypeError("History items must be dictionaries")

        item_type = item.get("type")
        role = item.get("role")

        if item_type in {"user_input", "model_output", "function_result"}:
            gemini_history.append(item)
        elif item_type == "function_call" and "call_id" not in item:
            # Gemini Interactions function calls are already in the target shape.
            gemini_history.append(item)
        elif role in {"user", "assistant"}:
            accepted = {"input_text", "text"} if role == "user" else {"output_text", "text"}
            content = text_parts(item.get("content", []), accepted)
            if content:
                gemini_history.append({
                    "type": "user_input" if role == "user" else "model_output",
                    "content": content,
                })
        elif item_type == "function_call":
            arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError("Function call arguments must be valid JSON") from exc
            gemini_history.append({
                "type": "function_call",
                "id": item.get("call_id") or item.get("id"),
                "name": item["name"],
                "arguments": arguments,
            })
        elif item_type == "function_call_output":
            output = item.get("output", "")
            gemini_history.append({
                "type": "function_result",
                "call_id": item.get("call_id"),
                "name": item.get("name", ""),
                "result": [{"type": "text", "text": str(output)}],
            })
        else:
            raise ValueError(f"Unsupported history item format: {item_type or role!r}")

    return gemini_history