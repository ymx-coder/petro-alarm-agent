"""复核值班员看到的聚合信息和工具回放的实际决策来源。"""

from datetime import datetime, timedelta

import pytest

from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM, OpenAICompatibleLLMClient
from petro_alarm_agent.agent.graph import AlarmTroubleshootingAgent
from petro_alarm_agent.config import Settings
from petro_alarm_agent.evaluation.conversations import _full_tool_payload
from petro_alarm_agent.evaluation.ranking import eval_tool_selection_80
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.storage import OfflineSQLiteRepository
from petro_alarm_agent.tools import ReadonlyToolService


@pytest.mark.parametrize("offset_days", [0, 7])
def test_status_answer_and_baseline_share_authorized_summary(
    seeded_repo: OfflineSQLiteRepository, reference_now: datetime, offset_days: int
) -> None:
    operator = OperatorContext(operator_id="a1", allowed_zones=["ZONE_A"])
    tools = ReadonlyToolService(
        seeded_repo, reference_time=reference_now + timedelta(days=offset_days)
    )
    agent = AlarmTroubleshootingAgent(
        settings=Settings(_env_file=None, session_db_path=None),
        tool_service=tools,
        llm_client=OfflineSchemaRouterLLM(),
    )
    reply = agent.invoke_turn(session_id="status", user_message="P-101A", operator=operator)
    compact = agent.get_session_snapshot("status", operator).last_tool_payload
    full = _full_tool_payload(
        tools=tools,
        operator=operator,
        tool_name=reply.selected_tool,
        device_id="P-101A",
        compact_payload=compact,
    )
    # 72：全量基线是未精简台账+告警表，不再掺精简汇总字段；
    # 精简汇总须能由全量告警表逐项复算，证明两者同源同授权范围。
    full_alarms = full["alarms"]
    assert compact["status"]["alarm_count_24h"] == len(full_alarms)
    assert compact["status"]["critical_alarm_count_24h"] == sum(
        alarm["severity"] == "CRITICAL" for alarm in full_alarms
    )
    assert compact["status"]["latest_fault_code"] == (
        full_alarms[0]["fault_code"] if full_alarms else None
    )
    alarms = tools.get_recent_alarms(device_id="P-101A", operator=operator)
    if offset_days:
        assert not alarms
        assert "近24小时未查到告警" in reply.answer
        assert "最新故障码" not in reply.answer
    else:
        critical = sum(alarm["severity"] == "CRITICAL" for alarm in alarms)
        assert f"近24小时共{len(alarms)}条告警" in reply.answer
        assert f"严重告警{critical}条" in reply.answer
        assert alarms[0]["fault_code"] in reply.answer


def test_mixed_routes_count_correct_fallbacks_without_poisoning_other_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = OpenAICompatibleLLMClient(base_url="http://unused.invalid", api_key="", model="stub")

    def fake_completion(*, messages, tools):
        if messages[-1]["content"] == "P-101A":
            raise TimeoutError("模拟远程超时")
        call = {"function": {"name": "get_device_status", "arguments": '{"device_id": "P-101B"}'}}
        return {"choices": [{"message": {"tool_calls": [call]}}]}

    monkeypatch.setattr(llm, "_chat_completion", fake_completion)
    cases = [
        {
            "case_id": key,
            "user_message": message,
            "active_device_id": None,
            "active_fault_code": None,
            "expected_tool": expected,
        }
        for key, message, expected in (
            ("local", "P-101A", "get_device_status"),
            ("api", "P-101B", "get_device_status"),
            ("blocked", "远程重启RBT-01", "block_control_intent"),
        )
    ]
    report = eval_tool_selection_80(
        settings=Settings(_env_file=None), llm_client=llm, cases_data=cases
    )
    assert report["configured_router_mode"] == llm.mode == "openai_compatible:stub"
    assert report["router_mode"] == "mixed"
    assert report["fallback_count"] == 3
    assert report["total_decisions"] == 9
    for result in report["iterations"].values():
        assert result["error_count"] == 0
        assert result["fallback_count"] == 1
        assert result["case_modes"] == {
            "local": "offline_schema_router_fallback",
            "api": "openai_compatible:stub",
            "blocked": "control_guard",
        }
