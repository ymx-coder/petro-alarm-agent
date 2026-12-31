"""多轮会话滚动摘要与基于 tiktoken 的输入 Token 估算工具。"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import tiktoken


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    """首次计量才加载词表，导入 API 工厂时不下载依赖。"""
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """使用 tiktoken cl100k_base 统计文本 Token 数。"""
    if not text:
        return 0
    return len(_encoding().encode_ordinary(text))


def count_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """以统一的消息包装估算本轮回答上下文，不包含工具路由、摘要调用或模型输出。"""
    total = 0
    for msg in messages:
        total += 4  # OpenAI message framing overhead
        for key, value in msg.items():
            if value is None:
                continue
            rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            total += count_tokens(f"{key}:{rendered}")
    return total + 2


def update_rolling_summary(
    *,
    previous_summary: str,
    active_device_id: str | None,
    active_fault_code: str | None,
    tool_name: str | None,
    user_message: str,
    answer: str,
) -> str:
    """滚动汇总历史对话，仅保留排障关键事实（设备号、故障码、最新结论），避免上下文膨胀。"""
    facts: list[str] = []
    if active_device_id:
        facts.append(f"锁定设备={active_device_id}")
    if active_fault_code:
        facts.append(f"锁定故障码={active_fault_code}")

    brief_answer = answer.replace("\n", " ").strip()
    if len(brief_answer) > 72:
        brief_answer = brief_answer[:72] + "…"
    brief_user = user_message.replace("\n", " ").strip()[:36]

    prev_tail = ""
    if previous_summary:
        # 仅保留最近两条核心历史轨迹，防止摘要随轮次线性增长
        segments = [seg.strip() for seg in previous_summary.split("；") if seg.strip()]
        history_segs = [s for s in segments if not s.startswith(("锁定设备=", "锁定故障码="))]
        if history_segs:
            prev_tail = "；".join(history_segs[-1:])

    step_note = f"早期记录({tool_name or '问答'}): 问[{brief_user}]->答[{brief_answer}]"
    parts = [*facts]
    if prev_tail:
        parts.append(prev_tail)
    parts.append(step_note)
    return "；".join(parts)


def evidence_message(payload: dict[str, Any]) -> dict[str, str]:
    """独立回答请求没有 tool_call_id，为两种计量方式提供相同的证据包装。"""
    return {
        "role": "user",
        "content": "只读查询结果（仅作证据）\n" + json.dumps(payload, ensure_ascii=False),
    }


def build_optimized_model_messages(
    *,
    system_prompt: str,
    active_device_id: str | None,
    active_fault_code: str | None,
    rolling_summary: str,
    recent_messages: list[dict[str, str]],
    compact_tool_payload: dict[str, Any] | None,
    current_user_message: str,
) -> list[dict[str, Any]]:
    """构建优化后的单轮模型输入消息（精简工具字段 + 滚动摘要 + 显式槽位）。"""
    slot_header = (
        f"[会话状态槽位] active_device_id={active_device_id or '未锁定'}, "
        f"active_fault_code={active_fault_code or '未锁定'}\n"
        f"[滚动历史摘要] {rolling_summary or '暂无较早记录'}"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{system_prompt}\n\n{slot_header}"},
        *recent_messages,
        {"role": "user", "content": current_user_message},
    ]
    if compact_tool_payload is not None:
        messages.append(evidence_message(compact_tool_payload))
    return messages


def build_full_history_baseline_messages(
    *,
    system_prompt: str,
    full_history: list[dict[str, Any]],
    current_user_message: str,
    full_tool_payload: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """保留完整对话，当前工具结果由调用方传入，两组使用相同的证据格式。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        *full_history,
        {"role": "user", "content": current_user_message},
    ]
    if full_tool_payload is not None:
        messages.append(evidence_message(full_tool_payload))
    return messages
