"""Labelled investigation cases built from the ground truth of a PnL engine run."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from ..world import World


@dataclass
class Case:
    seed: int
    day: int
    date: str
    kind: str  # incident | reversal | false_alarm | stress_day | routine
    alarm: bool | None
    truth_cause: str
    truth_target: str
    truth_desk: str | None
    truth_break_eur: float
    truth_escalate: bool
    incident_type: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def canonical_target(t: str) -> str:
    """Canonical field id, so that 'vol_node:CAC:3.0:0.90' == 'vol_node:CAC:3:0.9'."""
    t = (t or "").strip()
    if not t:
        return ""
    if ":" not in t:
        return f"trade:{t}" if "-" in t else t
    kind, *parts = t.split(":")
    if kind == "vol_node" and len(parts) == 3:
        try:
            return f"vol_node:{parts[0]}:{float(parts[1]):g}:{float(parts[2]):g}"
        except ValueError:
            return t
    if kind == "curve_pillar" and len(parts) == 1:
        try:
            return f"curve_pillar:{float(parts[0].rstrip('yY')):g}"
        except ValueError:
            return t
    return t


def truth_field(incident_type: str, target: str) -> str:
    if incident_type == "stale_spot":
        return f"spot:{target}"
    if incident_type == "stale_vol_surface":
        return f"vol_surface:{target}"
    if incident_type == "vol_point_spike":
        m = re.match(r"(\w+) vol ([\d.]+)y x (\d+)%", target)
        return f"vol_node:{m.group(1)}:{float(m.group(2)):g}:{int(m.group(3)) / 100:g}" if m else target
    if incident_type == "curve_pillar_error":
        m = re.search(r"([\d.]+)y", target)
        return f"curve_pillar:{float(m.group(1)):g}" if m else target
    return f"trade:{target}"


def build_cases(world: World, n_routine: int = 5, rng_seed: int = 0) -> list[Case]:
    v, t = world.view, world.truth
    seed = int(world.config.pnl_seed)
    lo, hi = v.first_eval_day, v.n_days - 1
    mat = v.materiality_eur
    cases: dict[int, Case] = {}

    def alarm(d: int) -> bool | None:
        r = float(v.alarm_ratio.iloc[d])
        return None if np.isnan(r) else bool(r > 1.0)

    def desk_of(d: int) -> str:
        return str(t.desk_break.iloc[d].idxmax())

    for inc in t.incidents.itertuples():
        d = int(inc.day)
        if not lo <= d < hi:
            continue
        field = truth_field(inc.type, inc.target)
        brk = float(t.break_size.iloc[d])
        cases[d] = Case(seed, d, v.date(d), "incident", alarm(d), inc.type, field, desk_of(d), brk, brk > mat, inc.type)
        r = d + 1
        brk_r = float(t.break_size.iloc[r])
        cases[r] = Case(
            seed,
            r,
            v.date(r),
            "reversal",
            alarm(r),
            "reversal_of_previous_day",
            field,
            desk_of(r),
            brk_r,
            False,
            inc.type,
        )
    for d in t.market_event_days:
        if lo <= d <= hi and d not in cases:
            cases[d] = Case(seed, d, v.date(d), "stress_day", alarm(d), "no_operational_issue", "", None, 0.0, False)
    for d in range(lo, hi + 1):
        if d not in cases and alarm(d):
            cases[d] = Case(seed, d, v.date(d), "false_alarm", True, "no_operational_issue", "", None, 0.0, False)
    if t.holdout is not None:
        for h in t.holdout.itertuples():
            d = int(h.day)
            cases[d] = Case(
                seed,
                d,
                v.date(d),
                "holdout",
                None,
                "other_data_error",
                h.field,
                h.desk,
                float(h.break_eur),
                float(h.break_eur) > mat,
                h.type,
            )
            cases[d + 1] = Case(
                seed,
                d + 1,
                v.date(d + 1),
                "holdout_reversal",
                None,
                "reversal_of_previous_day",
                h.field,
                h.reversal_desk,
                float(h.reversal_break_eur),
                False,
                h.type,
            )
    rng = np.random.default_rng([seed, rng_seed])
    quiet = [d for d in range(lo, hi + 1) if d not in cases and d - 1 not in cases]
    for d in sorted(rng.choice(quiet, size=min(n_routine, len(quiet)), replace=False)):
        d = int(d)
        cases[d] = Case(seed, d, v.date(d), "routine", alarm(d), "no_operational_issue", "", None, 0.0, False)
    return [cases[d] for d in sorted(cases)]


def stratified_subset(cases: list[Case], n: int, seed: int = 0) -> list[Case]:
    """At most n cases, keeping the mix of kinds (round-robin over kinds, shuffled)."""
    if n >= len(cases):
        return cases
    rng = np.random.default_rng(seed)
    by_kind: dict[str, list[Case]] = {}
    for c in cases:
        by_kind.setdefault(c.kind, []).append(c)
    for lst in by_kind.values():
        rng.shuffle(lst)
    out: list[Case] = []
    while len(out) < n:
        for k in sorted(by_kind):
            if by_kind[k] and len(out) < n:
                out.append(by_kind[k].pop())
    return sorted(out, key=lambda c: (c.seed, c.day))
