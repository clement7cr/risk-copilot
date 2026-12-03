"""README figure: the deterministic SOP on known incident types vs hold-out types.

python scripts/make_figure.py outputs/eval_playbook/cases.csv docs/figures/sop_known_vs_holdout.png
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
LABELS = {
    "stale_spot": "Stale index close",
    "stale_vol_surface": "Stale vol surface",
    "vol_point_spike": "Bad vol quote",
    "curve_pillar_error": "Wrong curve pillar",
    "missing_trade": "Trade missing in FO",
    "quantity_error": "Wrong FO quantity",
    "dividend_yield_error": "Wrong dividend yield",
    "stale_curve": "Whole curve not refreshed",
    "vol_surface_shift": "Whole vol surface shifted",
}


def main(cases_csv: str, out_png: str) -> None:
    df = pd.read_csv(cases_csv)
    rows = []
    inc = df[df.kind == "incident"]
    for t in [
        "stale_spot",
        "stale_vol_surface",
        "vol_point_spike",
        "curve_pillar_error",
        "missing_trade",
        "quantity_error",
    ]:
        g = inc[inc.incident_type == t]
        rows.append((LABELS[t], (g.cause_correct & g.target_correct.astype(bool)).mean(), len(g), "known"))
    rev = df[df.kind == "reversal"]
    rows.append(
        (
            "Reversal of yesterday's break",
            (rev.cause_correct & rev.target_correct.astype(bool)).mean(),
            len(rev),
            "known",
        )
    )
    ok = df[df.truth_cause == "no_operational_issue"]
    rows.append(("No operational issue", ok.cause_correct.mean(), len(ok), "known"))
    hold = df[df.kind == "holdout"]
    for t in ["dividend_yield_error", "stale_curve", "vol_surface_shift"]:
        g = hold[hold.incident_type == t]
        rows.append((LABELS[t], g.target_correct.astype(bool).mean(), len(g), "holdout"))

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
    y = list(range(len(rows)))[::-1]
    y = [v + (0.6 if r[3] == "known" else 0.0) for v, r in zip(y, rows, strict=True)]
    for yi, (_label, val, n, grp) in zip(y, rows, strict=True):
        color = BLUE if grp == "known" else ORANGE
        ax.barh(yi, val * 100, height=0.62, color=color, edgecolor="white", linewidth=2)
        ax.text(max(val * 100, 0) + 1.5, yi, f"{val:.0%}  (n={n})", va="center", ha="left", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5, color=TEXT)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=TEXT2, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title(
        "Deterministic SOP: cases where the root cause and faulty input are found",
        loc="left",
        fontsize=11.5,
        color=TEXT,
        pad=22,
    )
    ax.text(
        0,
        1.02,
        "Blue: incident types the SOP was written for. Orange: hold-out types it was never written for.",
        transform=ax.transAxes,
        fontsize=9,
        color=TEXT2,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    ax.legend(handles, ["Known types", "Hold-out types"], loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white")
    print(f"saved {out_png}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
