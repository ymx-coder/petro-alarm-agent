"""逐轮复用同一次图执行结果，输出全量台账+全历史与精简字段+全历史双口径消融。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import fmean
from typing import Any

from petro_alarm_agent.adapters import LLMClient
from petro_alarm_agent.agent import AlarmTroubleshootingAgent
from petro_alarm_agent.agent.memory import (
    build_full_history_baseline_messages,
    count_messages_tokens,
    evidence_message,
)
from petro_alarm_agent.config import Settings
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService


def _full_tool_payload(
    *,
    tools: ReadonlyToolService,
    operator: OperatorContext,
    tool_name: str | None,
    device_id: str | None,
    compact_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """构造未精简工具字段基线（含完整台账或完整传感器告警载荷）用于严格消融对比。"""
    if not compact_payload:
        return None
    if tool_name == "get_device_status" and device_id:
        status = tools.get_device_status(device_id=device_id, operator=operator, compact=False)
        # 完整台账没有跨表汇总字段。复用本轮查到的统计，保证两组输入包含同样的业务事实。
        compact_status = compact_payload["status"]
        # Detect a changing data source instead of comparing token counts from
        # two different logical observations. Timestamp spelling can differ
        # between JSON ("Z") and isoformat ("+00:00").
        if any(
            key in compact_status and status.get(key) != compact_status[key]
            for key in ("device_id", "name", "zone", "status")
        ) or (
            "key_metrics" in compact_status
            and status.get("latest_metrics") != compact_status["key_metrics"]
        ) or (
            "last_reported_at" in compact_status
            and datetime.fromisoformat(status["last_reported_at"])
            != datetime.fromisoformat(compact_status["last_reported_at"])
        ):
            raise ValueError("评测完整台账与图执行时的精简状态已变化，请先固定回放数据。")
        for field in ("alarm_count_24h", "critical_alarm_count_24h", "latest_fault_code"):
            if field in compact_status:
                status[field] = compact_status[field]
        return {"status": status}
    if tool_name == "get_recent_alarms" and device_id:
        hours = int(compact_payload.get("hours", 24))
        alarms = tools.get_recent_alarms(
            device_id=device_id, operator=operator, hours=hours, compact=False
        )
        compact_alarms = compact_payload.get("alarms", [])
        total_count = compact_payload.get("total_alarm_count", len(compact_alarms))
        if len(alarms) != total_count or len(alarms) < len(compact_alarms) or any(
            any(full.get(field) != compact.get(field) for field in (
                "alarm_id", "device_id", "fault_code", "severity", "title"
            ))
            or datetime.fromisoformat(full["triggered_at"])
            != datetime.fromisoformat(compact["triggered_at"])
            for full, compact in zip(alarms, compact_alarms, strict=False)
        ):
            raise ValueError("评测完整告警与图执行时的精简告警已变化，请先固定回放数据。")
        return {"device_id": device_id, "hours": hours, "alarms": alarms}
    return compact_payload


def eval_multiturn_20(
    *,
    settings: Settings,
    tools: ReadonlyToolService,
    llm_client: LLMClient,
    audit_store: AuditStore,
    sessions_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """以一组为单位验收。从第二轮核对告警开始，每轮都应保留设备号和故障码。"""
    agent = AlarmTroubleshootingAgent(
        settings=settings,
        tool_service=tools,
        llm_client=llm_client,
        audit_store=audit_store,
        prompt_version=settings.prompt_version,
    )
    is_remote = str(getattr(llm_client, "mode", "")).startswith("openai_compatible")

    def _run_session(item: dict[str, Any]) -> dict[str, Any]:
        sid = item["session_id"]
        op = OperatorContext(
            operator_id=f"eval_{sid.lower()}",
            role="duty_operator",
            allowed_zones=item["allowed_zones"],
        )
        history_compact: list[dict[str, str]] = []
        history_full: list[dict[str, str]] = []
        turns = []
        for no, message in enumerate(item["turns"], start=1):
            response = agent.invoke_turn(session_id=sid, user_message=message, operator=op)
            payload = agent.get_session_snapshot(sid, operator=op).last_tool_payload
            full_payload = _full_tool_payload(
                tools=tools,
                operator=op,
                tool_name=response.selected_tool,
                device_id=response.active_device_id,
                compact_payload=payload,
            )
            baseline_compact_tools = build_full_history_baseline_messages(
                system_prompt=agent.prompt_bundle["system_prompt"],
                full_history=history_compact,
                current_user_message=message,
                full_tool_payload=payload,
            )
            baseline_full_ledger = build_full_history_baseline_messages(
                system_prompt=agent.prompt_bundle["system_prompt"],
                full_history=history_full,
                current_user_message=message,
                full_tool_payload=full_payload,
            )
            turns.append(
                {
                    "turn": no,
                    "tool": response.selected_tool,
                    "device_id": response.active_device_id,
                    "fault_code": response.active_fault_code,
                    "slots_correct": (
                        response.active_device_id == item["expected_device_id"]
                        and response.active_fault_code == item["expected_fault_code"]
                        and not response.interrupted
                    )
                    if no >= 2
                    else None,
                    "full_ledger_full_history_tokens": count_messages_tokens(baseline_full_ledger),
                    "full_history_tokens": count_messages_tokens(baseline_compact_tools),
                    "compact_tokens": response.input_tokens_estimate,
                }
            )
            history_compact.append({"role": "user", "content": message})
            history_full.append({"role": "user", "content": message})
            if payload:
                history_compact.append(evidence_message(payload))
            if full_payload:
                history_full.append(evidence_message(full_payload))
            history_compact.append({"role": "assistant", "content": response.answer})
            history_full.append({"role": "assistant", "content": response.answer})

        return {
            "session_id": sid,
            "turns": turns,
            "retained": all(t["slots_correct"] for t in turns[1:]),
        }

    if is_remote:
        with ThreadPoolExecutor(max_workers=4) as ex:
            traces = list(ex.map(_run_session, sessions_data))
    else:
        traces = [_run_session(item) for item in sessions_data]

    checked = [t for session in traces for t in session["turns"]]
    base_full_ledger = fmean(t["full_ledger_full_history_tokens"] for t in checked)
    base_compact = fmean(t["full_history_tokens"] for t in checked)
    compact = fmean(t["compact_tokens"] for t in checked)
    retained = sum(s["retained"] for s in traces)
    return {
        "total_sessions": len(traces),
        "total_turns": len(checked),
        "both_retained_count": retained,
        "both_retained_rate_pct": round(100 * retained / len(traces), 2),
        "avg_input_tokens_optimized": round(compact, 2),
        "avg_input_tokens_compact_tools_full_history": round(base_compact, 2),
        "avg_input_tokens_full_ledger_full_history": round(base_full_ledger, 2),
        "token_reduction_history_compaction_only_pct": round(100 * (1 - compact / base_compact), 2),
        "token_reduction_full_optimization_pct": round(100 * (1 - compact / base_full_ledger), 2),
        "turn_traces": traces,
    }
