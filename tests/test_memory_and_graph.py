"""检查跨轮状态、窗口移出时机及摘要对回答上下文长度的影响。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from petro_alarm_agent.adapters.llm import MockLLMClient
from petro_alarm_agent.agent import AlarmTroubleshootingAgent
from petro_alarm_agent.agent.memory import (
    build_full_history_baseline_messages,
    count_messages_tokens,
)
from petro_alarm_agent.config import Settings
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.storage import OfflineSQLiteRepository
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService


def test_multiturn_slot_retention_and_token_savings(
    seeded_repo: OfflineSQLiteRepository,
    reference_now: datetime,
    tmp_path: Path,
) -> None:
    settings = Settings(llm_mode="mock", embedding_mode="offline", storage_backend="offline")
    audit = AuditStore(tmp_path / "audit.sqlite3")
    tools = ReadonlyToolService(seeded_repo, audit_store=audit, reference_time=reference_now)
    agent = AlarmTroubleshootingAgent(
        settings=settings,
        tool_service=tools,
        llm_client=MockLLMClient(),
        audit_store=audit,
    )
    op = OperatorContext(operator_id="op_a", role="duty_operator", allowed_zones=["ZONE_A"])

    turns = [
        "帮我看看催化区进料泵的状态",
        "我指的是 P-101A，查下它近24小时告警",
        "针对刚才查到的主要故障码，帮我找下检修规程",
        "继续看下这一故障现场听诊和油质核对要点是什么",
        "再确认一下现在它的实时指标有没有超限",
    ]
    optimized_tokens: list[int] = []
    baseline_tokens: list[int] = []
    full_history: list[dict[str, object]] = []

    for turn_no, msg in enumerate(turns, start=1):
        resp = agent.invoke_turn(session_id="sess-mt-1", user_message=msg, operator=op)
        optimized_tokens.append(resp.input_tokens_estimate)
        snapshot = agent.get_session_snapshot("sess-mt-1", operator=op)
        assert len(snapshot.recent_messages) <= 2 * settings.max_recent_messages
        if turn_no <= 3:
            # 第一次确认设备会清空候选轮，窗口未满时不应重复发送摘要。
            assert not snapshot.rolling_summary
        else:
            assert snapshot.rolling_summary
            assert msg not in snapshot.rolling_summary

        # 构造未优化基线（完整历史 + 完整台账字段）
        full_payload: dict[str, object] | None = None
        if resp.selected_tool == "get_device_status" and resp.active_device_id:
            full_payload = tools.get_device_status(
                device_id=resp.active_device_id, operator=op, compact=False
            )
        elif resp.selected_tool == "get_recent_alarms" and resp.active_device_id:
            full_payload = {
                "device_full": tools.get_device_status(
                    device_id=resp.active_device_id, operator=op, compact=False
                ),
                "alarms_full": tools.get_recent_alarms(
                    device_id=resp.active_device_id, operator=op, compact=False
                ),
            }
        elif resp.selected_tool == "resolve_device":
            full_payload = {
                "candidates_full": [
                    tools.get_device_status(device_id=c.device_id, operator=op, compact=False)
                    for c in resp.candidate_devices
                ]
            }
        elif resp.selected_tool == "search_sop" and resp.active_device_id:
            full_payload = {
                "device_full": tools.get_device_status(
                    device_id=resp.active_device_id, operator=op, compact=False
                ),
                "citations": resp.citations,
            }

        base_msgs = build_full_history_baseline_messages(
            system_prompt=str(agent.prompt_bundle["system_prompt"]),
            full_history=full_history,
            current_user_message=msg,
            full_tool_payload=full_payload,
        )
        baseline_tokens.append(count_messages_tokens(base_msgs))
        full_history.append({"role": "user", "content": msg})
        if full_payload is not None:
            full_history.append({"role": "tool", "content": str(full_payload)})
        full_history.append({"role": "assistant", "content": resp.answer})

    snap = agent.get_session_snapshot("sess-mt-1", operator=op)
    assert snap.active_device_id == "P-101A"
    # 36：全程没人指明具体故障码，查告警不自动锁定，摘要也不得声称已锁定；
    # 设备槽位跨轮保留与 token 降幅仍是本测的断言主体。
    assert snap.active_fault_code is None
    assert "锁定设备=P-101A" in snap.rolling_summary
    assert "锁定故障码" not in snap.rolling_summary

    avg_opt = sum(optimized_tokens) / len(optimized_tokens)
    avg_base = sum(baseline_tokens) / len(baseline_tokens)
    reduction_ratio = 1.0 - (avg_opt / avg_base)
    assert reduction_ratio >= 0.40
