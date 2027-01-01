"""LangGraph 会话状态定义：显式持久化 active_device_id、active_fault_code 与结构化滚动摘要。"""

from __future__ import annotations

from typing import Any, TypedDict

from petro_alarm_agent.schemas import FaultCodeSource


class TroubleshootingState(TypedDict, total=False):
    """告警排障 LangGraph 状态。"""

    # 身份与请求上下文
    session_id: str
    request_id: str
    operator: dict[str, Any]
    user_message: str
    device_id_hint: str | None
    fault_code_hint: str | None

    # 显式持久化槽位（跨轮保留，追问同一故障时不丢失）
    active_device_id: str | None
    active_fault_code: str | None
    fault_code_source: FaultCodeSource | None
    alarm_window_hours: int

    # 结构化滚动摘要与滑动窗口最近消息（只汇总移出窗口的轮次）
    rolling_summary: str
    summary_entries: list[dict[str, Any]]
    recent_messages: list[dict[str, str]]
    turn_count: int

    # 单轮执行产物
    control_intent: bool
    control_category: str | None
    control_matched_text: str | None
    selected_tool: str | None
    tool_args: dict[str, Any]
    tool_payload: dict[str, Any]
    candidate_devices: list[dict[str, Any]]
    citations: list[str]
    explicit_fault_code: str | None
    answer: str
    interrupted: bool
    interrupt_reason: str | None
    manual_action_guidance: str | None
    input_tokens_estimate: int
    model_mode: str
