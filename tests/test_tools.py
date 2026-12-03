import json

import numpy as np

from risk_copilot.evaluation.cases import truth_field
from risk_copilot.tools import Toolbox, build_tools


def _tb(world):
    return Toolbox(build_tools(world))


def test_official_pnl_is_reproduced_exactly(world):
    v = world.view
    for d in range(1, v.n_days, 7):
        for desk in v.desks:
            assert abs(v.desk_hpl(d, desk) - v.hpl[desk].iloc[d]) < 1e-6


def test_tools_never_see_the_labels(world):
    v = world.view
    assert not any(hasattr(v, a) for a in ("labels", "incidents", "truth", "break_size"))
    tb = _tb(world)
    for d in sorted(world.truth.incidents.day)[:6]:
        for name in ("get_pnl_report", "check_market_data", "reconcile_positions"):
            text = tb.call(name, {"day": int(d)}).text
            for word in ("incident", "stale_spot", "quantity_error", "missing_trade", "vol_point_spike"):
                assert word not in text


def test_market_data_check_and_what_if_find_a_stale_spot(world, incident_days):
    d = incident_days["stale_spot"]
    target = truth_field("stale_spot", world.truth.incidents.set_index("day").loc[d, "target"])
    tb = _tb(world)
    md = tb.call("check_market_data", {"day": d}).content
    assert target in md["unchanged_vs_previous_day"]
    wi = tb.call("what_if_pnl", {"day": d, "fixes": [target]}).content
    row = max(wi["desks"], key=lambda r: abs(r["pnl_change_eur"]))
    assert (
        abs(abs(row["pnl_change_eur"]) - world.truth.break_size.iloc[d])
        <= 0.05 * world.truth.break_size.iloc[d] + 2_000
    )


def test_position_reconciliation_and_reversal(world, incident_days):
    d = incident_days.get("missing_trade") or incident_days["quantity_error"]
    tb = _tb(world)
    rec = tb.call("reconcile_positions", {"day": d}).content
    assert rec["n_breaks"] == 1
    field = rec["breaks"][0]["field"]
    assert tb.call("reconcile_positions", {"day": d + 1}).content["n_breaks"] == 0
    wi = tb.call("what_if_pnl", {"day": d + 1, "fixes": [f"previous_day:{field}"]}).content
    row = max(wi["desks"], key=lambda r: abs(r["pnl_change_eur"]))
    assert row["unexplained_reduction_pct"] > 80


def test_clean_day_has_only_vendor_noise(world):
    v = world.view
    lab = world.truth.labels
    clean = [d for d in range(v.first_eval_day, v.n_days) if not lab.label.iloc[d] and not lab.label.iloc[d - 1]][:10]
    tb = _tb(world)
    for d in clean:
        md = tb.call("check_market_data", {"day": d}).content
        assert md["unchanged_vs_previous_day"] == []
        assert all(b["x_tolerance"] < 4 for b in md["breaks"])
        assert tb.call("reconcile_positions", {"day": d}).content["n_breaks"] == 0


def test_bad_arguments_get_instructive_errors(world):
    tb = _tb(world)
    r = tb.call("what_if_pnl", {"day": 200, "fixes": ["spot:NOPE"]})
    assert not r.ok and "unknown underlying" in r.content["error"]
    r = tb.call("get_pnl_report", {"day": "two hundred"})
    assert not r.ok and "invalid input" in r.content["error"]
    r = tb.call("book_trade", {"qty": 1})
    assert not r.ok and "unknown tool" in r.content["error"]
    assert all(t.read_only for t in tb.tools.values())


def test_capital_is_computed_on_the_same_book(world, incident_days):
    cap = world.capital
    tb = _tb(world)
    assert set(cap.trade_info.index) == set(world.view.trades.index)  # one book for PnL and capital
    d = 200
    k = cap.to_capital_day(d)
    capital = float(cap.daily.iloc[k]["capital"])
    assert abs(cap.euler_trades[k].sum() - capital) < 1e-6 * capital  # Euler: contributions add up to the capital
    ch = tb.call("explain_capital_change", {"day": d}).content
    assert ch["position_effect_eur"] == 0 and ch["n_new_trades"] == 0  # static book: market effect only
    assert abs(ch["change_eur"] - ch["market_effect_eur"] - ch["formula_jump_eur"]) <= 2
    # a trade missing from the FO feed also distorts regulatory capital, on that day only
    dm = incident_days["missing_trade"]
    c = tb.call("get_capital", {"day": dm}).content
    assert c["fo_position_break_capital_impact_eur"] != 0
    assert "fo_position_break_capital_impact_eur" not in tb.call("get_capital", {"day": dm + 1}).content
    hp = tb.call("get_capital_hedge_proposal", {}).content
    assert hp["capital_after_optimal_eur"] < hp["capital_before_eur"]
    r = tb.call("get_capital", {"day": world.view.n_days + 5})
    assert not r.ok and "capital history covers" in r.content["error"]
    json.dumps(hp)
    assert np.isfinite(capital)
