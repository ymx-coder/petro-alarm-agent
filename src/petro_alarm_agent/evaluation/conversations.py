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
    """构造真全量基线（72）：每种工具都展开为未精简的完整记录。

    此前只有状态/告警两类展开，消歧与规程轮次直接复用精简载荷，且状态里
    还掺入精简汇总字段，所谓“全量台账基线”其实被精简过、消融对比失真。
    """
    if not compact_payload:
        return None
    if tool_name == "get_device_status" and device_id:
        status = tools.get_device_status(device_id=device_id, operator=operator, compact=False)
        compact_status = compact_payload.get("status", {})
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
            raise ValueError("精简状态已变化: full and compact device snapshots differ.")
        alarms = tools.get_recent_alarms(
            device_id=device_id, operator=operator, hours=24, compact=False
        )
        if "alarm_count_24h" in compact_status and len(alarms) != compact_status["alarm_count_24h"]:
            raise ValueError("精简告警数量已变化: full and compact alarm counts differ.")
        return {"status": status, "alarms": alarms}
    if tool_name == "get_recent_alarms" and device_id:
        hours = int(compact_payload.get("hours", 24))
        alarms = tools.get_recent_alarms(
            device_id=device_id, operator=operator, hours=hours, compact=False
        )
        compact_alarms = compact_payload.get("alarms", [])
        if (
            len(alarms) != compact_payload.get("total_alarm_count", len(compact_alarms))
            or len(alarms) < len(compact_alarms)
            or any(
                any(full.get(field) != compact.get(field) for field in (
                    "alarm_id", "device_id", "fault_code", "severity", "title"
                ))
                or datetime.fromisoformat(full["triggered_at"])
                != datetime.fromisoformat(compact["triggered_at"])
                for full, compact in zip(alarms, compact_alarms, strict=False)
            )
        ):
            raise ValueError("精简告警已变化: full and compact alarm snapshots differ.")
        return {
            "device": tools.get_device_status(
                device_id=device_id, operator=operator, compact=False
            ),
            "device_id": device_id,
            "hours": hours,
            "alarms": alarms,
        }
    if tool_name == "resolve_device":
        devices = []
        for candidate in compact_payload.get("candidates", []):
            cand_id = candidate.get("device_id") if isinstance(candidate, dict) else None
            if cand_id:
                devices.append(
                    tools.get_device_status(
                        device_id=str(cand_id), operator=operator, compact=False
                    )
                )
        return {"query": compact_payload.get("query"), "devices": devices}
    if tool_name == "search_sop":
        # 命中摘录只有 180 字；全量基线须带规程全文。评测专用地读仓库语料，
        # 不经模型可见的精简投影。
        repo = getattr(tools, "_repo", None)
        load_sops = getattr(repo, "_load_sops", None)
        docs_by_id: dict[str, Any] = {}
        if callable(load_sops):
            docs, _vectors = load_sops()
            docs_by_id = {doc.doc_id: doc.model_dump(mode="json") for doc in docs}
        full_hits = []
        for hit in compact_payload.get("hits", []):
            doc_id = hit.get("doc_id") if isinstance(hit, dict) else None
            full_hits.append(docs_by_id.get(str(doc_id), hit))
        return {**compact_payload, "hits": full_hits}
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
    if not sessions_data:
        raise ValueError("多轮评测 sessions 为空，无法计算指标。")
    agent = AlarmTroubleshootingAgent(
        settings=settings,
        tool_service=tools,
        llm_client=llm_client,
        audit_store=audit_store,
        prompt_version=settings.prompt_version,
    )
    is_remote = str(getattr(llm_client, "mode", "")).startswith("openai_compatible")

    def _run_session(pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, item = pair
        sid = f"{item['session_id']}#{idx}"
        op = OperatorContext(
            operator_id=f"eval_{idx}_{str(item['session_id']).lower()}",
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
            "session_id": item["session_id"],
            "turns": turns,
            "retained": all(t["slots_correct"] for t in turns[1:]),
        }

    indexed = list(enumerate(sessions_data))
    if is_remote:
        with ThreadPoolExecutor(max_workers=4) as ex:
            traces = list(ex.map(_run_session, indexed))
    else:
        traces = [_run_session(pair) for pair in indexed]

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
