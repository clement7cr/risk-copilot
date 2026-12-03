"""Tool registry and dispatcher.

Every tool is a plain Python function returning a JSON-serialisable dict, described by a JSON
schema. The `Toolbox` is the only path from the model to the engines. For each call it:

1. refuses unknown tools;
2. validates the arguments against the schema, and answers with an instructive error the
   model can act on;
3. runs the function and catches its errors;
4. scans the output for text that looks like instructions (indirect prompt injection) and
   wraps it as untrusted data;
5. gives the result a short reference (`c01`, `c02`, ...) that answers cite as evidence;
6. records the call in the session history (read by the guardrails) and in the audit log.

All registered tools are read-only. The model cannot send, book or modify anything.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from ..guardrails.sanitize import sanitize


class ToolError(ValueError):
    """An error whose message is shown to the model so it can correct the call."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., dict]
    read_only: bool = True
    terminal: bool = False  # calling it ends the task (answer submission)

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


@dataclass
class ToolResult:
    ref: str
    call_id: str
    name: str
    args: dict
    ok: bool
    content: dict
    latency_s: float
    alerts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return json.dumps(self.content, separators=(",", ":"), ensure_ascii=False, default=_json_default)


def _json_default(x: Any):
    if hasattr(x, "item"):
        return x.item()
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return str(x)


class Toolbox:
    def __init__(self, tools: list[Tool], audit=None, context: dict | None = None):
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("duplicate tool names")
        self.tools = {t.name: t for t in tools}
        self.audit = audit
        self.context = context or {}
        self.history: list[ToolResult] = []

    # ------------------------------------------------------------------ introspection
    def specs(self, include_terminal: bool = True) -> list[dict]:
        return [t.spec() for t in self.tools.values() if include_terminal or not t.terminal]

    def is_terminal(self, name: str) -> bool:
        return name in self.tools and self.tools[name].terminal

    def results(self, name: str | None = None, ok_only: bool = True) -> list[ToolResult]:
        return [r for r in self.history if (name is None or r.name == name) and (r.ok or not ok_only)]

    def by_ref(self, ref: str) -> ToolResult | None:
        return next((r for r in self.history if r.ref == ref), None)

    # ------------------------------------------------------------------ dispatch
    def validate(self, name: str, args: Any) -> dict:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name!r}; available tools: {sorted(self.tools)}")
        if not isinstance(args, dict):
            raise ToolError("tool input must be a JSON object")
        validator = jsonschema.Draft202012Validator(self.tools[name].input_schema)
        errors = sorted(validator.iter_errors(args), key=lambda e: list(e.path))
        if errors:
            msgs = [f"{'/'.join(map(str, e.path)) or '(input)'}: {e.message}" for e in errors[:5]]
            raise ToolError("invalid input: " + "; ".join(msgs))
        return args

    def call(self, name: str, args: Any, call_id: str = "") -> ToolResult:
        ref = f"c{len(self.history) + 1:02d}"
        t0 = time.perf_counter()
        alerts: list[str] = []
        try:
            args = self.validate(name, args)
            out = self.tools[name].fn(**args)
            content, alerts = sanitize(out)
            content = {"call_ref": ref, **content}
            ok = True
        except ToolError as exc:
            content, ok = {"call_ref": ref, "error": str(exc)}, False
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            content, ok = {"call_ref": ref, "error": f"{type(exc).__name__}: {exc}"}, False
        res = ToolResult(
            ref,
            call_id,
            name,
            dict(args) if isinstance(args, dict) else {},
            ok,
            content,
            time.perf_counter() - t0,
            alerts,
        )
        self.history.append(res)
        if self.audit is not None:
            self.audit.record(
                "tool_call",
                ref=ref,
                call_id=call_id,
                tool=name,
                args=res.args,
                ok=ok,
                result=content,
                latency_s=round(res.latency_s, 4),
                alerts=alerts,
            )
        return res
