import asyncio
import json

import pytest

from risk_copilot.agent import ScriptedBackend
from risk_copilot.agent.types import AssistantTurn
from risk_copilot.report.morning import build_morning_report
from risk_copilot.report.outbox import Outbox


def test_morning_report_is_a_grounded_draft(world, incident_days, tmp_path):
    day = (
        max(d for d in incident_days.values() if d >= world.capital.offset)
        if any(d >= world.capital.offset for d in incident_days.values())
        else world.capital_truth.big_trade_day
    )
    box = Outbox(tmp_path / "outbox")
    rep = build_morning_report(world, day, outbox=box)
    assert rep.summary_grounding.ok, rep.summary_grounding.ungrounded
    assert "DRAFT, pending human approval" in rep.markdown and "## Regulatory capital" in rep.markdown
    assert "position break also distorts regulatory capital" in rep.markdown
    pending = box.list("pending_approval")
    assert any(i["kind"] == "morning_report" for i in pending)
    item = box.decide(pending[0]["id"], True, "analyst")
    assert item["status"] == "approved" and (tmp_path / "outbox" / "sent" / f"{item['id']}.md").exists()
    with pytest.raises(ValueError):
        box.decide(item["id"], True, "analyst")


def test_llm_summary_with_invented_number_falls_back_to_template(world, tmp_path):
    day = 250
    liar = ScriptedBackend(lambda t, n: AssistantTurn("Capital rose by EUR 99.99m, a record.", []))
    rep = build_morning_report(world, day, summary_backend=liar)
    assert rep.summary_source.startswith("template (LLM summary rejected")
    assert "99.99m" not in rep.markdown


def test_mcp_server_exposes_tools_and_number_check(world):
    pytest.importorskip("mcp")
    from risk_copilot.mcp_server import build_server

    server, tb = build_server(world.config, audit_path=None)

    async def go():
        names = {t.name for t in await server.list_tools()}
        assert {"get_pnl_report", "what_if_pnl", "explain_capital_change", "verify_numbers"} <= names
        r = await server.call_tool("get_pnl_report", {"day": 200})
        content = json.loads(r.content[0].text)
        hpl = content["desks"][0]["hpl_eur"]
        v = await server.call_tool("verify_numbers", {"text": f"HPL was {hpl:,.0f} EUR, not 123,456,789."})
        return json.loads(v.content[0].text)

    out = asyncio.run(go())
    assert out["ok"] is False and out["ungrounded"] == ["123,456,789"]
    assert len(out["grounded"]) == 1
