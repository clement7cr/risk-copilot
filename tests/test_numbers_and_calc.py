import pytest

from risk_copilot.guardrails.numbers import check_grounding, extract_numbers
from risk_copilot.tools.calc import safe_eval
from risk_copilot.tools.registry import ToolError


def test_extract_handles_units_scales_and_identifiers():
    text = (
        "On 2021-03-15 EQD lost EUR -1.23m (c03). SX5E fell 2.5%, vol_node:CAC:3:0.9 is off by +3.1 vol pts, "
        "the 5y pillar by 12.5 bp. Trade EQD-034 has qty x -1, 250k, 1,234,567 and (1.2m)."
    )
    got = {(m.raw, m.unit) for m in extract_numbers(text)}
    assert ("EUR -1.23m", "") in got and ("2.5%", "%") in got and ("+3.1 vol pts", "volpt") in got
    assert ("12.5 bp", "bp") in got and ("250k", "") in got and ("1,234,567", "") in got
    raws = {m.raw for m in extract_numbers(text)}
    # identifiers, dates, tenors and call refs are not numbers
    for ident in ("2021", "03", "034", "5", "3", "0.9"):
        assert ident not in raws


def test_grounding_respects_printed_precision_and_units():
    src = [("c01", {"a": -1_234_567.0, "pct": 97.43, "ret": 0.025, "bp": 0.00125, "note": "move +0.94%"})]
    ok = check_grounding("Loss of EUR 1.23m, 97.4% explained, index -2.5%, 12.5 bp, true move 0.94%.", src)
    assert ok.ok, ok.ungrounded
    bad = check_grounding("Loss of EUR 1.25m and 3 desks", src)  # 1.25m is outside [1.2345 +- 0.005]m
    assert bad.ungrounded == ["EUR 1.25m"] and bad.exempt == ["3"]


def test_safe_calculator():
    assert safe_eval("(-1234567 + 1201000) / -1234567 * 100") == pytest.approx(2.719, abs=1e-3)
    assert safe_eval("abs(-3) + max(1, 2) + sqrt(16)") == 9
    for evil in ("__import__('os').system('ls')", "open('x')", "a + 1", "(1).real", "2 ** 1000"):
        with pytest.raises(ToolError):
            safe_eval(evil)
