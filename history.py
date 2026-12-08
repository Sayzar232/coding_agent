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


def format_to_gemini(history: ChatHistory):
    gemini_history = []
    if not isinstance(history, ChatHistory):
        raise TypeError("Expected a ChatHistory instance")
    items = history.history

    for item in items:
        item_type = item.get("type")
        if item_type == "user":
            gemini_history.append({"type": "user_input", "content": [{"type": "text", "text": item.get("content", "")}]})
        elif item_type == "assistant":
            gemini_history.append({"type": "model_output", "content": [{"type": "text", "text": item.get("content", "")}]})
        elif item_type == "tool_call":
            gemini_history.append({"type": "thought", "signature": "skip_thought_signature_validator"})
            gemini_history.append({
                "type": "function_call",
                "id": item.get("call_id"),
                "name": item.get("name"),
                "arguments": item.get("arguments", {}),
            })
        elif item_type == "tool_call_result":
            gemini_history.append({
                "type": "function_result",
                "call_id": item.get("call_id"),
                "name": item.get("name", ""),
                "result": [{"type": "text", "text": item.get("output", "")}],
            })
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
