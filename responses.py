from dataclasses import dataclass


@dataclass
class FunctionCall:
    call_id: str
    name: str
    arguments: dict
    request_id: str = None


@dataclass
class Usage:
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_tokens: int
    id: str = None


@dataclass
class ResponseOutput:
    function_calls: list[FunctionCall]
    output_text: str
    model: str
    usage: Usage
    created_at: float = None
    id: str = None