"""No invented numbers: every figure written by the model must be traceable to a tool output.

The checker extracts the numbers of a text (amounts with k / m / bn, percentages, basis
points, vol points, plain numbers) and looks for each in the numeric content of the tool
outputs of the session. A mention matches a source value if they agree within the mention's
printed precision: "EUR -1.23m" matches any source in [1.225m, 1.235m] in absolute value;
"97%" matches 97 or 0.97; "12.5 bp" matches 12.5 or 0.00125.

Not checked, by design: identifiers (SX5E, EQD-034, c03, vol_node:CAC:3:0.9), tenors (5y),
dates (2021-03-15), years, and small integers used for counting ("two trades", "3 desks").

Limit: grounding is not correctness. A number can exist in some tool output and still be
used in the wrong place. The evidence verifier (evidence.py) adds semantic checks for the
key figures of a diagnosis.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

_SCALES = {
    "k": 1e3,
    "K": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "M": 1e6,
    "MM": 1e6,
    "million": 1e6,
    "millions": 1e6,
    "bn": 1e9,
    "billion": 1e9,
    "billions": 1e9,
}
_UNITS = {
    "%": "%",
    "pct": "%",
    "percent": "%",
    "bp": "bp",
    "bps": "bp",
    "basis points": "bp",
    "vol pts": "volpt",
    "vol pt": "volpt",
    "vol points": "volpt",
    "vol point": "volpt",
    "volpts": "volpt",
}

_SUFFIX = (
    r"(?:\s?(?P<suffix>%|pct\b|percent\b|bps?\b|basis points\b|vol\s?pts?\b|vol points?\b|"
    r"million(?:s)?\b|billion(?:s)?\b|bn\b|mn\b|MM\b|[kKmM]\b))?"
)
_NUMBER = re.compile(
    r"(?<![\w.:/\-+])"
    r"(?P<sign>[-+−])?\s?(?P<cur>€|EUR\s?|\$)?\s?(?P<sign2>[-−])?"
    r"(?P<int>\d{1,3}(?:[,  ]\d{3})+|\d+)(?P<frac>\.\d+)?" + _SUFFIX + r"(?![\w:/\-]|[.,]\w)"
)


@dataclass(frozen=True)
class NumberMention:
    raw: str
    value: float  # signed, before scale
    scale: float
    decimals: int
    unit: str  # "", "%", "bp", "volpt"
    start: int

    @property
    def magnitude(self) -> float:
        return abs(self.value) * self.scale

    def candidates(self, x: float) -> list[float]:
        x = abs(x)
        if self.unit == "%":
            return [x, 100 * x]
        if self.unit == "bp":
            return [x, 1e4 * x]
        if self.unit == "volpt":
            return [x, 100 * x]
        return [x]

    def matches(self, x: float) -> bool:
        tol = 0.5 * 10 ** (-self.decimals) * self.scale
        return any(abs(self.magnitude - c) <= tol + 1e-9 * max(1.0, c) for c in self.candidates(x))


def extract_numbers(text: str) -> list[NumberMention]:
    out = []
    for m in _NUMBER.finditer(text):
        digits = m.group("int")
        if not re.fullmatch(r"\d+", digits) and not re.fullmatch(r"\d{1,3}(?:[,  ]\d{3})+", digits):
            continue
        val = float(re.sub(r"[,  ]", "", digits) + (m.group("frac") or ""))
        if m.group("sign") in ("-", "−") or m.group("sign2"):
            val = -val
        suffix = (m.group("suffix") or "").strip()
        suffix_norm = re.sub(r"\s+", " ", suffix)
        scale, unit = 1.0, ""
        if suffix_norm in _SCALES:
            scale = _SCALES[suffix_norm]
        elif suffix_norm.lower().replace("volpts", "vol pts") in _UNITS:
            unit = _UNITS[suffix_norm.lower().replace("volpts", "vol pts")]
        elif suffix_norm.lower() in _UNITS:
            unit = _UNITS[suffix_norm.lower()]
        decimals = len(m.group("frac") or "") - (1 if m.group("frac") else 0)
        out.append(NumberMention(m.group(0).strip(), val, scale, decimals, unit, m.start()))
    return out


def collect_numbers(obj: Any) -> list[float]:
    """Every number in a tool output: numeric leaves and numbers written inside strings."""
    acc: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, int | float):
            if math.isfinite(float(x)):
                acc.append(float(x))
        elif isinstance(x, str):
            for mm in extract_numbers(x):
                acc.append(mm.value * mm.scale)
                if mm.unit:
                    acc.append(mm.value)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list | tuple):
            for v in x:
                walk(v)

    walk(obj)
    return acc


@dataclass
class GroundingReport:
    n_mentions: int = 0
    grounded: list[tuple[str, str]] = field(default_factory=list)  # (mention, source ref)
    ungrounded: list[str] = field(default_factory=list)
    exempt: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.ungrounded

    def message(self) -> str:
        return (
            "These numbers are not traceable to any tool output: "
            + ", ".join(repr(u) for u in self.ungrounded)
            + ". Every number you write must come from a tool output. For a derived figure (sum, "
            "difference, ratio, percentage) call the `calculate` tool first; otherwise remove the number."
        )


def check_grounding(text: str, sources: list[tuple[str, Any]], small_int: int = 10) -> GroundingReport:
    """`sources`: (reference, tool output) pairs of the session."""
    pools = [(ref, collect_numbers(content)) for ref, content in sources]
    rep = GroundingReport()
    for m in extract_numbers(text):
        rep.n_mentions += 1
        is_int = m.decimals == 0 and m.scale == 1.0 and m.unit == ""
        if is_int and (abs(m.value) <= small_int or 1990 <= m.value <= 2100):
            rep.exempt.append(m.raw)
            continue
        ref = next((r for r, nums in pools if any(m.matches(x) for x in nums)), None)
        if ref is None:
            rep.ungrounded.append(m.raw)
        else:
            rep.grounded.append((m.raw, ref))
    return rep
