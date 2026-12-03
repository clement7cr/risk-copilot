"""Provider-neutral conversation types shared by the agent loop and the model backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __iadd__(self, other: Usage) -> Usage:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        return self


@dataclass
class AssistantTurn:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = ""
    raw: Any = None  # provider-native content, sent back unchanged (e.g. thinking blocks)


@dataclass
class ToolMessage:
    call_id: str
    name: str
    text: str
    is_error: bool = False


@dataclass
class Task:
    kind: str  # "investigate" or "ask"
    prompt: str
    day: int | None = None
    meta: dict = field(default_factory=dict)


# transcript entries:
#   {"role": "user", "text": str}
#   {"role": "assistant", "turn": AssistantTurn}
#   {"role": "tool", "results": list[ToolMessage]}
Transcript = list[dict]
