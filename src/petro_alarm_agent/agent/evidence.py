"""把已授权的告警事件与同类设备规程关联，限制回答可以引用的证据。"""

from __future__ import annotations

from typing import Any

from petro_alarm_agent.schemas import OperatorContext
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
) -> dict[str, Any]:
    """检索候选与回答引用分开。Top-K 可用于测召回，回答只采用适用的规程。"""
    device_type = None
    alarm = None
    if device_id:
        device_type = tools.authorized_device(operator, device_id).device_type
        recent = tools.get_recent_alarms(
            device_id=device_id,
            hours=24,
            operator=operator,
            session_id=session_id,
            request_id=request_id,
        )
        # 缺少故障码时，不能仅凭“最新”把一条无关告警绑定到用户描述的现象。
        alarm = next((item for item in recent if item["fault_code"] == fault_code), None)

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
        "query": query,
        "device_id": device_id,
        "fault_code": fault_code,
        "matching_alarm": alarm,
        "hits": [hit.model_dump() for hit in eligible[:1]],
    }
