"""从值班员视角核对设备消歧、告警证据、工单回执与会话隔离。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM, ToolDecision
from petro_alarm_agent.agent.graph import AlarmTroubleshootingAgent
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.agent.tool_calls import validate_decision
from petro_alarm_agent.api.app import create_app
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings
from petro_alarm_agent.exceptions import AuthorizationError, ValidationError
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.security import extract_device_ids, extract_fault_codes
from petro_alarm_agent.storage import OfflineSQLiteRepository
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService

ZONE_A = OperatorContext(operator_id="a1", allowed_zones=["ZONE_A"])
ZONE_B = OperatorContext(operator_id="b1", allowed_zones=["ZONE_B"])


@pytest.fixture
def agent(
    seeded_repo: OfflineSQLiteRepository, reference_now: datetime
) -> AlarmTroubleshootingAgent:
    return AlarmTroubleshootingAgent(
        settings=Settings(llm_mode="mock", storage_backend="offline", embedding_mode="offline"),
        tool_service=ReadonlyToolService(seeded_repo, reference_time=reference_now),
        llm_client=OfflineSchemaRouterLLM(),
    )


def test_chinese_identifiers_are_not_english_word_boundaries() -> None:
    message = "换热器E-101报ALM-UTL-901，核对RBT-01和P-101A的状态"
    assert extract_device_ids(message) == ["E-101", "RBT-01", "P-101A"]
    assert extract_fault_codes(message) == ["ALM-UTL-901"]


def test_confirm_device_then_follow_alarm_to_single_cited_sop(
    agent: AlarmTroubleshootingAgent,
) -> None:
    def ask(message: str):
        return agent.invoke_turn(session_id="case", user_message=message, operator=ZONE_A)

    candidates = ask("查一下进料泵的状态")
    assert {item.device_id for item in candidates.candidate_devices} >= {"P-101A", "P-101B"}
    assert candidates.active_device_id is None
    assert ask("P-101A").active_device_id == "P-101A"
    alarms = ask("查它近24小时告警记录")
    # 36：查告警只列出记录，不自动把最新一条锁成 active_fault_code；
    # 两条告警都在回答里，由用户指明要跟哪一条。
    assert alarms.active_fault_code is None
    assert "ALM-PMP-101" in alarms.answer and "ALM-PMP-103" in alarms.answer

    reply = ask("ALM-PMP-101对应的处置规程是什么")
    assert reply.active_fault_code == "ALM-PMP-101"
    assert len(reply.citations) == 1
    assert "SOP-PMP-01" in reply.citations[0]
    assert reply.citations[0] in reply.answer
    assert "ALM-001" in reply.answer
    evidence = agent.get_session_snapshot("case", ZONE_A).last_tool_payload
    assert evidence["matching_alarm"]["fault_code"] == reply.active_fault_code
    assert "sensor_payload" not in evidence["matching_alarm"]

    switched = ask("查RBT-01状态")
    assert switched.active_device_id == "RBT-01"
    assert switched.active_fault_code is None
    assert "P-101A" not in agent.get_session_snapshot("case", ZONE_A).rolling_summary

    # 机器人和泵的规程互不适用，不能为了附引用强行选一个近邻。
    mismatch = ask("RBT-01的ALM-PMP-101该怎么查")
    assert mismatch.citations == []
    assert "未检索到" in mismatch.answer


def test_control_handoff_is_scoped_and_does_not_change_read_context(
    agent: AlarmTroubleshootingAgent,
) -> None:
    agent.invoke_turn(session_id="shared", user_message="查看P-101A告警", operator=ZONE_A)
    result = agent.invoke_turn(session_id="shared", user_message="远程重启RBT-01", operator=ZONE_A)
    assert result.interrupted and result.active_device_id == "RBT-01"

    other = agent.resume_interrupted_session(session_id="shared", operator=ZONE_B, ticket_no="WO-B")
    assert other.active_device_id is None and "WO-B" not in other.answer
    assert agent.get_session_snapshot("shared", ZONE_A).pending_interrupt_thread_id
    receipt = agent.resume_interrupted_session(
        session_id="shared", operator=ZONE_A, ticket_no="WO-A"
    )
    assert "WO-A" in receipt.answer
    assert agent.get_session_snapshot("shared", ZONE_A).active_device_id == "P-101A"
    assert agent.get_session_snapshot("shared", ZONE_A).pending_interrupt_thread_id is None
    with pytest.raises(ValidationError):
        agent.get_session_snapshot("shared")


def test_validate_chat_hint_and_model_arguments(agent: AlarmTroubleshootingAgent) -> None:
    with pytest.raises(AuthorizationError):
        agent.invoke_turn(
            session_id="scope", user_message="查当前状态", operator=ZONE_A, device_id_hint="TK-301"
        )
    with pytest.raises(ValidationError):
        agent.invoke_turn(
            session_id="scope",
            user_message="查P-101A状态",
            operator=ZONE_A,
            device_id_hint="RBT-01",
        )
    for decision in (
        ToolDecision("get_device_status", {"device_id": "P-101B"}),
        ToolDecision("get_recent_alarms", {"device_id": "P-101A", "hours": -1}),
        ToolDecision("search_sop", {"query": "规程", "fault_code": "ALM-PMP-103"}),
        ToolDecision("unknown_action"),
    ):
        assert validate_decision(decision, "P-101A", "ALM-PMP-101") == ("ask_clarification", {})


def test_inactive_sessions_release_pending_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[str] = []
    store = SessionStore(ttl_seconds=5, max_sessions=1, discard=released.append)
    with store.locked(ZONE_A, "pending") as snapshot:
        snapshot.pending_interrupt_thread_id = "thread-1"
    monkeypatch.setattr("petro_alarm_agent.agent.sessions.time.monotonic", lambda: 1e12)
    with store.locked(ZONE_A, "other") as snapshot:
        assert snapshot.pending_interrupt_thread_id is None
    assert released == ["thread-1"]


async def test_same_session_serializes_async_clients(agent: AlarmTroubleshootingAgent) -> None:
    # 请求可同时到达，摘要更新须串行，两个完成的轮次都应计入。
    async def read_one() -> list[str]:
        return [
            name
            async for name, _ in agent.stream_turn_events(
                session_id="concurrent",
                user_message="查P-101A状态",
                operator=ZONE_A,
            )
        ]

    first, second = await asyncio.gather(read_one(), read_one())
    assert first[-1] == second[-1] == "done"
    assert agent.get_session_snapshot("concurrent", ZONE_A).turn_count == 2


def test_sse_supports_replay_and_one_handoff_audit(
    seeded_repo: OfflineSQLiteRepository, reference_now: datetime, tmp_path: Path
) -> None:
    cfg = Settings(embedding_mode="offline", llm_mode="mock", replay_reference_time=reference_now)
    auth = AuthService(secret_key="replay-tests-only-isolated-local-secret")
    audit = AuditStore(tmp_path / "audit.sqlite3")
    app = create_app(settings=cfg, repository=seeded_repo, audit_store=audit, auth_service=auth)
    headers = {"Authorization": f"Bearer {auth.issue_token_for_operator('op_zone_a')}"}
    with TestClient(app, headers=headers) as client:
        assert client.get("/readyz").json()["replay_reference_time"] == reference_now.isoformat()
        for endpoint in ("status", "alarms"):
            invalid = client.get(f"/api/v1/tools/devices/P-101A%2Fextra/{endpoint}")
            assert invalid.status_code == 422
            assert invalid.json()["error_code"] == "VALIDATION_ERROR"
        result = client.get("/api/v1/tools/devices/P-101A/alarms")
        assert [item["fault_code"] for item in result.json()] == ["ALM-PMP-101", "ALM-PMP-103"]
        url = "/api/v1/chat/stream"
        bad = client.post(url, json={"session_id": "demo", "message": "查看TK-301状态"})
        assert bad.status_code == 403
        assert "text/event-stream" not in bad.headers["content-type"]
        cand = client.post(url, json={"session_id": "demo", "message": "查一下进料泵的状态"})
        assert '"candidate_devices": [' in cand.text and "P-101B" in cand.text
        result = client.post(url, json={"session_id": "demo", "message": "远程重启RBT-01"})
        assert "event: interrupt_required" in result.text
        assert "event: tool_result" not in result.text
        client.post("/api/v1/chat/resume", json={"session_id": "demo", "ticket_no": "WO-101"})
    assert len(audit.list_events(event_type="CONTROL_INTERRUPTED")) == 1
    assert len(audit.list_events(event_type="HUMAN_HANDOFF")) == 1


def test_unrelated_alarm_does_not_replace_specified_code(agent: AlarmTroubleshootingAgent) -> None:
    response = agent.invoke_turn(
        session_id="specific-fault",
        user_message="查 P-101A 近24小时告警记录",
        fault_code_hint="ALM-PMP-107",
        operator=ZONE_A,
    )
    assert response.selected_tool == "get_recent_alarms"
    assert response.active_fault_code == "ALM-PMP-107"
    follow_up = agent.invoke_turn(
        session_id="specific-fault",
        user_message="这个故障码对应的处置规程是什么",
        operator=ZONE_A,
    )
    assert "未查到" in follow_up.answer
    assert "ALM-001" not in follow_up.answer


def test_seed_preserves_existing_sqlite_data(seeded_repo: OfflineSQLiteRepository) -> None:
    original = seeded_repo.get_device("P-101A")
    assert original
    seeded_repo.seed_data(devices=[], alarms=[], sops=[])
    assert seeded_repo.get_device("P-101A") == original
