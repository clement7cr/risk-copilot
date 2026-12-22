"""Model backends. The agent loop talks to every model through the same `step()` interface.

* `AnthropicBackend`: Claude through the Messages API (tool use).
* `OpenAICompatBackend`: any OpenAI-compatible chat-completions endpoint with function calling,
  e.g. a local model served by Ollama (http://localhost:11434/v1), vLLM, or a hosted API.
* `ScriptedBackend`: replays a fixed policy; used by the tests (no network, no key).
* `PlaybookBackend` (playbook.py): the deterministic standard operating procedure.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from .types import AssistantTurn, Task, ToolCall, ToolMessage, Transcript, Usage

# USD per million tokens (input, output, cache-read multiplier). Claude API list prices, December 2026:
# check https://platform.claude.com/docs/en/about-claude/pricing before relying on the cost figures.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0, 0.025),
    "claude-opus-5-5": (4.0, 20.0, 0.05),
    "claude-sonnet-5-5": (2.0, 10.0, 0.05),
    "claude-haiku-5-5": (0.10, 0.50, 0.10),
}


def cost_usd(model: str, usage: Usage) -> float | None:
    if model not in PRICES:
        return None
    p_in, p_out, r = PRICES[model]
    return (
        usage.input_tokens * p_in
        + usage.cache_write_tokens * 1.25 * p_in
        + usage.cache_read_tokens * r * p_in
        + usage.output_tokens * p_out
    ) / 1e6


class Backend:
    name = "base"
    model = ""

    def start(self, task: Task) -> None:  # called once per task
        pass

    def step(self, system: str, transcript: Transcript, tools: list[dict], max_tokens: int) -> AssistantTurn:
        raise NotImplementedError


# ---------------------------------------------------------------------------- Anthropic
class AnthropicBackend(Backend):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-5-5", client: Any = None, cache_prompt: bool = True):
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("pip install 'risk-copilot[anthropic]' to use the Claude backend") from exc
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("set ANTHROPIC_API_KEY to use the Claude backend")
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.cache_prompt = cache_prompt

    @staticmethod
    def to_messages(transcript: Transcript) -> list[dict]:
        msgs: list[dict] = []

        def push_user(blocks: list[dict]) -> None:
            # consecutive user content (tool results, then a nudge) must share one message,
            # with the tool_result blocks first
            if msgs and msgs[-1]["role"] == "user":
                msgs[-1]["content"].extend(blocks)
            else:
                msgs.append({"role": "user", "content": blocks})

        for e in transcript:
            if e["role"] == "user":
                push_user([{"type": "text", "text": e["text"]}])
            elif e["role"] == "assistant":
                turn: AssistantTurn = e["turn"]
                if turn.raw is not None:
                    content = turn.raw
                else:
                    content = ([{"type": "text", "text": turn.text}] if turn.text else []) + [
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in turn.tool_calls
                    ]
                msgs.append({"role": "assistant", "content": content})
            elif e["role"] == "tool":
                push_user(
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.call_id,
                            "content": r.text,
                            **({"is_error": True} if r.is_error else {}),
                        }
                        for r in e["results"]
                    ]
                )
        return msgs

    def step(self, system: str, transcript: Transcript, tools: list[dict], max_tokens: int) -> AssistantTurn:
        tool_specs = [dict(t) for t in tools]
        sys_block: dict = {"type": "text", "text": system}
        if self.cache_prompt and tool_specs:
            tool_specs[-1] = {**tool_specs[-1], "cache_control": {"type": "ephemeral"}}
            sys_block["cache_control"] = {"type": "ephemeral"}
        kwargs = {"tools": tool_specs} if tool_specs else {}
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, system=[sys_block], messages=self.to_messages(transcript), **kwargs
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        usage = Usage(
            u.input_tokens,
            u.output_tokens,
            getattr(u, "cache_read_input_tokens", 0) or 0,
            getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        return AssistantTurn(text, calls, usage, resp.stop_reason or "", raw=resp.content)


# ---------------------------------------------------------------------------- OpenAI-compatible
class ContextTruncatedError(RuntimeError):
    """The model server dropped part of the conversation."""


class OpenAICompatBackend(Backend):
    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, client: Any = None):
        if client is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("pip install 'risk-copilot[openai]' to use an OpenAI-compatible backend") from exc
            client = openai.OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY") or "local")
        self.client = client
        self.model = model
        self._last_prompt = 0

    def start(self, task: Task) -> None:
        self._last_prompt = 0

    def _check_context(self, prompt_tokens: int) -> None:
        """The transcript only grows, so the prompt can never get shorter, unless the server cut its beginning.

        Ollama does this silently (default window: 4,096 tokens): the model then loses its instructions and the tool
        results, and the evaluation would measure the truncation, not the model. Better to stop.
        """
        if 0 < prompt_tokens < self._last_prompt:
            raise ContextTruncatedError(
                f"the server truncated the conversation ({self._last_prompt} then {prompt_tokens} prompt tokens): "
                "enlarge the context window, e.g. for Ollama a Modelfile with 'PARAMETER num_ctx 12288'"
            )
        self._last_prompt = prompt_tokens or self._last_prompt

    @staticmethod
    def to_messages(system: str, transcript: Transcript) -> list[dict]:
        msgs: list[dict] = [{"role": "system", "content": system}]
        for e in transcript:
            if e["role"] == "user":
                msgs.append({"role": "user", "content": e["text"]})
            elif e["role"] == "assistant":
                turn: AssistantTurn = e["turn"]
                m: dict = {"role": "assistant", "content": turn.text or None}
                if turn.tool_calls:
                    m["tool_calls"] = [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                        for c in turn.tool_calls
                    ]
                msgs.append(m)
            elif e["role"] == "tool":
                msgs.extend({"role": "tool", "tool_call_id": r.call_id, "content": r.text} for r in e["results"])
        return msgs

    def step(self, system: str, transcript: Transcript, tools: list[dict], max_tokens: int) -> AssistantTurn:
        kwargs = (
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": t["input_schema"],
                        },
                    }
                    for t in tools
                ]
            }
            if tools
            else {}
        )
        resp = self.client.chat.completions.create(
            model=self.model, max_tokens=max_tokens, messages=self.to_messages(system, transcript), **kwargs
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__malformed_json__": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        u = resp.usage
        usage = Usage(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0) if u else Usage()
        self._check_context(usage.input_tokens)
        return AssistantTurn(msg.content or "", calls, usage, resp.choices[0].finish_reason or "")


# ---------------------------------------------------------------------------- scripted (tests)
class ScriptedBackend(Backend):
    """Replays a policy: f(transcript, step) -> AssistantTurn. Deterministic, offline."""

    name = "scripted"
    model = "scripted"

    def __init__(self, policy: Callable[[Transcript, int], AssistantTurn]):
        self.policy = policy
        self.n = 0

    def start(self, task: Task) -> None:
        self.n = 0

    def step(self, system: str, transcript: Transcript, tools: list[dict], max_tokens: int) -> AssistantTurn:
        self.n += 1
        return self.policy(transcript, self.n)


def last_tool_messages(transcript: Transcript) -> list[ToolMessage]:
    for e in reversed(transcript):
        if e["role"] == "tool":
            return e["results"]
        if e["role"] == "assistant":
            return []
    return []
