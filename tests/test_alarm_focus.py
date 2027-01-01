"""用独立场景验证排查重点。保留原有的手动选码测试与五轮回放数据。"""

from __future__ import annotations

import pytest

from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM
from petro_alarm_agent.agent.alarm_focus import select_focus
from petro_alarm_agent.agent.graph import AlarmTroubleshootingAgent
from petro_alarm_agent.config import Settings
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.tools import ReadonlyToolService

USER = OperatorContext(operator_id="focus-test", allowed_zones=["ZONE_A"])


@pytest.fixture
def tools(seeded_repo, reference_now):
    return ReadonlyToolService(seeded_repo, reference_time=reference_now)


def new_agent(tools, mode="priority"):
    return AlarmTroubleshootingAgent(
        settings=Settings(
            llm_mode="mock", storage_backend="offline", embedding_mode="offline",
            alarm_focus_mode=mode,
        ),
        tool_service=tools,
        llm_client=OfflineSchemaRouterLLM(),
    )


def ask(agent, message):
    return agent.invoke_turn(session_id="shift", operator=USER, user_message=message)


def test_focus_uses_all_distinct_codes_independent_of_order():
    weak = {"fault_code": "SENSOR-A", "severity": "LOW"}
    major = {"fault_code": "SENSOR-B", "severity": "HIGH"}
    duplicate = dict(major, severity="MEDIUM")
    assert select_focus([]) == (None, None)
    assert select_focus([major, duplicate]) == ("SENSOR-B", "single")
    rows = [weak] * 50 + [major, duplicate]
    assert select_focus(rows) == select_focus(rows[::-1]) == ("SENSOR-B", "priority")
    assert select_focus([major, dict(weak, severity="HIGH")]) == (None, "ambiguous")
    assert select_focus([major, dict(weak, severity="UNKNOWN")]) == (None, "ambiguous")


def test_recommendation_persists_but_never_becomes_user_confirmation(tools):
    first = ask(new_agent(tools), "查P-101A近24小时告警记录")
    assert first.active_fault_code == "ALM-PMP-101"
    assert first.fault_code_source == "priority" and first.confirmed_fault_code is None
    restored = new_agent(tools)
    follow = ask(restored, "刚才主要故障对应哪份检修规程？")
    assert follow.confirmed_fault_code is None and follow.fault_code_source == "priority"
    assert "ALM-001" in follow.answer and "SOP-PMP-01" in follow.citations[0]
    manual = ask(new_agent(tools, "manual"), "查它近24小时告警记录")
    assert manual.active_fault_code is None and manual.confirmed_fault_code is None


def test_explicit_lower_severity_wins_until_device_switch(tools):
    agent = new_agent(tools)
    ask(agent, "查P-101A近24小时告警记录")
    chosen = ask(agent, "ALM-PMP-103对应的处置规程是什么")
    assert chosen.confirmed_fault_code == chosen.active_fault_code == "ALM-PMP-103"
    assert "ALM-002" in chosen.answer and "SOP-PMP-03" in chosen.citations[0]
    listed = ask(agent, "查它近24小时告警记录")
    assert listed.confirmed_fault_code == "ALM-PMP-103"
    changed = ask(agent, "查RBT-01状态")
    assert changed.active_device_id == "RBT-01"
    assert changed.active_fault_code is changed.fault_code_source is None


def test_empty_window_clears_old_focus(tools):
    agent = new_agent(tools)
    assert ask(agent, "查P-101A近24小时告警记录").active_fault_code
    empty = ask(agent, "查它近1小时告警记录")
    assert empty.selected_tool == "get_recent_alarms"
    assert empty.active_fault_code is empty.fault_code_source is None
    assert agent.get_session_snapshot("shift", USER).alarm_window_hours == 1


@pytest.mark.parametrize("tie_before_listing", [True, False])
def test_tie_requires_selection_even_if_it_appears_after_listing(
    tools, monkeypatch, tie_before_listing
):
    agent = new_agent(tools)
    read = tools.get_recent_alarms

    def tied(**kwargs):
        return [dict(a, severity="HIGH") for a in read(**kwargs)]

    if tie_before_listing:
        monkeypatch.setattr(tools, "get_recent_alarms", tied)
    listed = ask(agent, "查P-101A近24小时告警记录")
    assert listed.fault_code_source == ("ambiguous" if tie_before_listing else "priority")
    monkeypatch.setattr(tools, "get_recent_alarms", tied)
    reply = ask(agent, "刚才主要故障对应哪份检修规程？")
    assert reply.active_fault_code is None and not reply.citations
    assert "故障码" in reply.answer
    explicit = ask(agent, "ALM-PMP-103对应的处置规程是什么")
    assert explicit.confirmed_fault_code == "ALM-PMP-103" and "ALM-002" in explicit.answer


@pytest.mark.parametrize("query", [
    "另一条告警对应哪份检修规程？", "另一个故障的规程呢", "电机温度高的规程呢",
    "刚才查到的 alm-002 对应的规程呢", "ALM-999对应的规程呢",
])
def test_followup_asking_about_another_alarm_does_not_reuse_top_hit(tools, query):
    agent = new_agent(tools)
    ask(agent, "查P-101A近24小时告警记录")
    result = ask(agent, query)
    assert result.selected_tool == "search_sop"
    assert result.active_fault_code is None and not result.citations


def test_window_from_sop_turn_is_retained_after_reload(tools):
    agent = new_agent(tools)
    ask(agent, "查P-101A近24小时告警记录")
    narrowed = ask(agent, "近3小时的检修规程呢")
    assert narrowed.fault_code_source == "single"
    assert "ALM-001" in narrowed.answer
    ask(agent, "ALM-PMP-103 近3小时的检修规程呢")
    restored = new_agent(tools)
    follow = ask(restored, "继续看检修规程")
    assert follow.selected_tool == "search_sop" and "ALM-002" not in follow.answer
    assert restored.get_session_snapshot("shift", USER).alarm_window_hours == 3
