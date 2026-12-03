"""The structured answer of a PnL break investigation (submitted through a terminal tool)."""

from __future__ import annotations

from ..tools.registry import Tool

ROOT_CAUSES = [
    "stale_spot",
    "stale_vol_surface",
    "vol_point_spike",
    "curve_pillar_error",
    "missing_trade",
    "quantity_error",
    "other_data_error",
    "reversal_of_previous_day",
    "no_operational_issue",
]


def diagnosis_tool(desks: list[str]) -> Tool:
    schema = {
        "type": "object",
        "properties": {
            "day": {"type": "integer", "minimum": 0},
            "desk": {"type": "string", "enum": list(desks), "description": "desk carrying the break"},
            "root_cause": {"type": "string", "enum": ROOT_CAUSES},
            "target": {
                "type": "string",
                "description": "field id of the faulty input (spot:<UND>, vol_surface:<UND>, vol_node:<UND>:<T>:<M>, "
                "curve_pillar:<T>, curve:EUR, div_yield:<UND>, trade:<ID>); for a reversal the field id of yesterday's faulty input; "
                "empty for no_operational_issue",
            },
            "pnl_impact_eur": {
                "type": "number",
                "description": "PnL error to correct = pnl_change_eur of the what_if_pnl run that fixes the root cause "
                "(for the desk); 0 for no_operational_issue",
            },
            "escalate": {"type": "boolean"},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "recommended_action": {"type": "string", "maxLength": 300},
            "evidence": {
                "type": "array",
                "items": {"type": "string", "pattern": "^c[0-9]{2,}$"},
                "minItems": 1,
                "description": "call_ref values (c01, c02, ...) of the tool calls supporting the diagnosis",
            },
            "narrative": {
                "type": "string",
                "maxLength": 1200,
                "description": "3-6 sentences for the risk manager; every number must come from a tool output",
            },
        },
        "required": [
            "day",
            "desk",
            "root_cause",
            "target",
            "pnl_impact_eur",
            "escalate",
            "confidence",
            "recommended_action",
            "evidence",
            "narrative",
        ],
        "additionalProperties": False,
    }
    return Tool(
        name="submit_diagnosis",
        description="Submit the final diagnosis of the investigation. It is checked against your tool calls "
        "(evidence, numbers, escalation policy); if rejected you get the reasons and can resubmit.",
        input_schema=schema,
        fn=lambda **_: {},
        terminal=True,
    )
