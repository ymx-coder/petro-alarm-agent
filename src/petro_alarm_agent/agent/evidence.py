"""把已授权的告警事件与同类设备规程关联，限制回答可以引用的证据。"""

from __future__ import annotations

from typing import Any

from petro_alarm_agent.agent.alarm_focus import mentions_other_alarm, select_focus
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.security import extract_alarm_ids
from petro_alarm_agent.tools.readonly_tools import ReadonlyToolService


def collect_sop_evidence(
    tools: ReadonlyToolService,
    *,
    operator: OperatorContext,
    device_id: str | None,
    fault_code: str | None,
    query: str,
    session_id: str,
    request_id: str,
    top_k: int,
    hours: int = 24,
    verify_focus: bool = False,
) -> dict[str, Any]:
    """检索候选与回答引用分开。Top-K 可用于测召回，回答只采用适用的规程。

    匹配告警的回溯窗口与用户本轮询问的窗口一致（hours），不再固定 24 小时，
    避免问近 72 小时却只在 24 小时内找对应告警而误报未查到。
    """
    window_hours = max(1, min(int(hours), 168))
    device_type = None
    alarm = None
    focus_source = None
    event_ids = extract_alarm_ids(query)
    selection = {"needs_selection": True, "matching_alarm": None, "hits": []}
    if event_ids and (not device_id or len(event_ids) != 1):
        return selection
    if device_id:
        device_type = tools.authorized_device(operator, device_id).device_type
        recent = tools.get_recent_alarms(
            device_id=device_id,
            hours=window_hours,
            operator=operator,
            session_id=session_id,
            request_id=request_id,
        )
        if verify_focus:
            latest, focus_source = select_focus(recent)
            if not fault_code or latest != fault_code or mentions_other_alarm(recent, fault_code, query):
                return selection
        # 缺少故障码时，不能仅凭“最新”把一条无关告警绑定到用户描述的现象。
        alarm = next(
            (item for item in recent if item["fault_code"] == fault_code
             and (not event_ids or item["alarm_id"].upper() in event_ids)),
            None,
        )
        if event_ids and not alarm:
            return selection

    hits = tools.search_sop(
        query=query,
        operator=operator,
        fault_code=fault_code,
        device_type=device_type,
        top_k=top_k,
        mode="hybrid",
        session_id=session_id,
        request_id=request_id,
    )
    if fault_code:
        eligible = [hit for hit in hits if fault_code in hit.fault_codes]
    else:
        eligible = [hit for hit in hits if hit.vector_score > 0]

    # 一次只引用最相关的一段，不把相邻的检索候选误写成支持同一结论的证据。
    return {
        **({"focus_source": focus_source} if focus_source else {}),
        "query": query,
        "device_id": device_id,
        "fault_code": fault_code,
        "hours": window_hours,
        "window_hours": window_hours,
        "matching_alarm": alarm,
        "hits": [hit.model_dump() for hit in eligible[:1]],
    }
