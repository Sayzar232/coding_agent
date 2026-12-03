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


def format_to_openai(history: list | ChatHistory):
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
