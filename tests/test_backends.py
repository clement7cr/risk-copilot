"""Backends against the real SDKs, with the HTTP layer mocked (no network, no API key)."""

import json

import pytest

from risk_copilot.agent import AnthropicBackend, OpenAICompatBackend, Task, run_task
from risk_copilot.evaluation.harness import investigation_toolbox

httpx = pytest.importorskip("httpx2")  # the Claude and OpenAI SDKs send requests with httpx2
anthropic = pytest.importorskip("anthropic")
openai = pytest.importorskip("openai")


def _anthropic_msg(content, stop="tool_use"):
    return {
        "id": "msg_x",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "cache_read_input_tokens": 500,
            "cache_creation_input_tokens": 0,
        },
    }


def test_anthropic_backend_full_loop(world, incident_days):
    day = incident_days["stale_spot"]
    requests = []
    script = [
        _anthropic_msg(
            [
                {"type": "thinking", "thinking": "Start with the controls.", "signature": "sig-1"},
                {"type": "tool_use", "id": "toolu_1", "name": "check_market_data", "input": {"day": day}},
            ]
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) <= len(script):
            return httpx.Response(200, json=script[len(requests) - 1])
        # second turn: read the tool result the backend sent, test the stale field, then submit
        last = body["messages"][-1]["content"]
        result = json.loads(last[0]["content"]) if isinstance(last[0]["content"], str) else None
        if result and "unchanged_vs_previous_day" in result:
            field = result["unchanged_vs_previous_day"][0]
            return httpx.Response(
                200,
                json=_anthropic_msg(
                    [
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "what_if_pnl",
                            "input": {"day": day, "fixes": [field]},
                        }
                    ]
                ),
            )
        wi = result
        row = max(wi["desks"], key=lambda r: abs(r["pnl_change_eur"]))
        diag = {
            "day": day,
            "desk": row["desk"],
            "root_cause": "stale_spot",
            "target": wi["fixes"][0],
            "pnl_impact_eur": row["pnl_change_eur"],
            "escalate": abs(row["pnl_change_eur"]) >= 100_000,
            "confidence": "high",
            "recommended_action": "Refresh the close.",
            "evidence": ["c01", "c02"],
            "narrative": "The FO close was not updated; correcting it removes the break.",
        }
        return httpx.Response(
            200,
            json=_anthropic_msg(
                [
                    {"type": "text", "text": "Submitting."},
                    {"type": "tool_use", "id": "toolu_3", "name": "submit_diagnosis", "input": diag},
                ]
            ),
        )

    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    backend = AnthropicBackend("claude-sonnet-5-5", client=client)
    tb = investigation_toolbox(world)
    run = run_task(
        backend, tb, Task("investigate", "Investigate.", day=day), materiality_eur=world.view.materiality_eur
    )
    assert run.status == "accepted", run.rejections
    assert run.usage.input_tokens == 3000 and run.cost_usd is not None and run.cost_usd > 0
    # request format: cached system prompt and tools, thinking block passed back unchanged,
    # tool_result answering the tool_use id in the following user message
    first, second = requests[0], requests[1]
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert second["messages"][1]["content"][0] == {
        "type": "thinking",
        "thinking": "Start with the controls.",
        "signature": "sig-1",
    }
    assert second["messages"][2]["content"][0]["type"] == "tool_result"
    assert second["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"


def test_openai_compatible_backend_parses_tool_calls():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen2.5:14b",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_pnl_report", "arguments": '{"day": 12}'},
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "get_pnl_report", "arguments": "{oops"},
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    client = openai.OpenAI(
        api_key="x", base_url="http://local/v1", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    b = OpenAICompatBackend("qwen2.5:14b", client=client)
    tools = [{"name": "get_pnl_report", "description": "d", "input_schema": {"type": "object", "properties": {}}}]
    turn = b.step("sys", [{"role": "user", "text": "hi"}], tools, 256)
    assert turn.tool_calls[0].args == {"day": 12}
    assert "__malformed_json__" in turn.tool_calls[1].args
    assert calls[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert calls[0]["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {}}
