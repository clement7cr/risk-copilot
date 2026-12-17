"""FRTB capital of the same book under the standardised approach (SA) and the internal model (IMA).

For each real-market window and book: the PnL engine's run, the SA capital of its book on the last
day (MAR21 sensitivities by bump-and-reprice, frtb-sa-engine), and the IMA capital on the same day
(pnl_explain.frtb_ima), with the backtesting add-on from `pnl-explain var`.

    python scripts/ima_vs_sa.py --market-data ../pnl-explain-engine/data/raw/refinitiv_compact.csv \
        --var-results ../pnl-explain-engine/outputs/var_real/var_backtest.csv --out outputs/ima_vs_sa
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def sa_capital(book, state) -> dict:
    from frtb_sa.capital.engine import CapitalEngine
    from frtb_sa.capital.inputs import keys_of, trade_matrix
    from frtb_sa.capital.structure import build_universe
    from frtb_sa.regulation.params import RegulatoryConfig

    from risk_copilot.world.shared_capital import book_sensitivities

    reg = RegulatoryConfig()
    q = np.array([t.quantity for t in book.trades])
    sens = book_sensitivities(book.trades, q, state, reg)
    engine = CapitalEngine(build_universe(sorted(set(keys_of(sens))), reg))
    tx, _ = trade_matrix(sens, engine.universe)
    bd = engine.breakdown(tx.sum(axis=0))
    by = bd["by_scenario"][bd["binding_scenario"]]
    return {
        "sa_capital": bd["capital"],
        "sa_equity": sum(v for k, v in by.items() if k.startswith("EQ")),
        "sa_interest_rate": sum(v for k, v in by.items() if k.startswith("GIRR")),
        "sa_binding_scenario": bd["binding_scenario"],
    }


def main() -> None:
    from pnl_explain import frtb_ima
    from pnl_explain.config import RunConfig, SimulationConfig
    from pnl_explain.pipeline import run_pipeline
    from pnl_explain.simulation.real_market import load_lseg_compact, real_market_path

    ap = argparse.ArgumentParser()
    ap.add_argument("--market-data", required=True)
    ap.add_argument("--var-results", required=True)
    ap.add_argument("--windows", default="2019-10-02,2021-09-14,2023-08-22,2024-12-18")
    ap.add_argument("--seeds", default="100,101,102,103")
    ap.add_argument("--out", default="outputs/ima_vs_sa")
    a = ap.parse_args()

    df = load_lseg_compact(a.market_data)
    hist = real_market_path(df, "2019-10-02", len(df.loc["2019-10-02":]), SimulationConfig())
    bt = pd.read_csv(a.var_results)
    rows = []
    for w in a.windows.split(","):
        for s in (int(x) for x in a.seeds.split(",")):
            t0 = time.perf_counter()
            res = run_pipeline(RunConfig(seed=s, market_data=a.market_data, market_start=w))
            last = len(res.dates) - 1
            m = bt[(bt.window == w) & (bt.seed == s) & (bt.desk == "BOOK") & (bt.model == "hs_full")]
            exc = int(m["exceptions_99"].iloc[0])
            ima = frtb_ima.ima_capital(res.book, res.market.states, res.cube.price, res.dates, hist.states,
                                       hist.dates, last, exc)
            sa = sa_capital(res.book, res.market.states[last])
            rows.append({"window": w, "seed": s, **ima, **sa, "ima_over_sa": ima["capital"] / sa["sa_capital"]})
            print(f"[ima vs sa] {w} seed {s}: SA {sa['sa_capital'] / 1e6:.1f}m, IMA {ima['capital'] / 1e6:.1f}m "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "ima_vs_sa.csv", index=False, float_format="%.4f")
    print(tab[["window", "seed", "date", "sa_capital", "capital", "ima_over_sa", "m_c"]].to_string(index=False))


if __name__ == "__main__":
    main()


def figure(csv: str, path: str) -> None:
    """SA against IMA capital of the 16 (window, book) pairs, with the diagonal."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = pd.read_csv(csv)
    colors = {"2019-10-02": "#257de0", "2021-09-14": "#f47230", "2023-08-22": "#00b894", "2024-12-18": "#6a4ce2"}
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=130)
    hi = 1.08 * max(t.sa_capital.max(), t.capital.max()) / 1e6
    ax.plot([0, hi], [0, hi], color="#b3b3b3", linewidth=1)
    ax.text(hi * 0.97, hi * 0.92, "IMA = SA", color="#666666", ha="right", fontsize=8.5)
    for w, g in t.groupby("window"):
        end = pd.Timestamp(g.date.iloc[0]).strftime("%b %Y")
        ax.scatter(g.sa_capital / 1e6, g.capital / 1e6, s=46, color=colors.get(w, "#191919"), edgecolor="white",
                   linewidth=0.8, label=f"book on {end}", zorder=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("standardised approach (SBM), EUR millions")
    ax.set_ylabel("internal model (IMA, modellable risk), EUR millions")
    ax.set_title("FRTB capital of the same 4 books on 4 dates", loc="left", fontsize=10.5, fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
