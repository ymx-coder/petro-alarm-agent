"""从当前设备已授权的告警窗口确定排查重点，不替值班员确认故障。"""

from __future__ import annotations

import re
from typing import Any, Literal

from petro_alarm_agent.schemas import FaultCodeSource

_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
_OTHER = re.compile(
    r"(?:另|换)[一1]?[条个项种]|另外|第二条|[上下]一条|(?:别的|其他|其它)(?:故障|告警|报警)"
)


def select_focus(
    alarms: list[dict[str, Any]],
) -> tuple[str | None, FaultCodeSource | None]:
    """同码重复上报算一个候选。最高等级并列不同码时，不以顺序打破平局。"""
    ranks: dict[str, int] = {}
    for alarm in alarms:
        code = alarm["fault_code"]
        severity = _RANK.get(alarm["severity"])
        if not code or severity is None:
            return None, "ambiguous"
        ranks[code] = max(ranks.get(code, 0), severity)
    if not ranks:
        return None, None
    highest = max(ranks.values())
    leaders = [code for code, rank in ranks.items() if rank == highest]
    if len(leaders) != 1:
        return None, "ambiguous"
    return leaders[0], "single" if len(ranks) == 1 else "priority"


def mentions_other_alarm(alarms: list[dict[str, Any]], code: str, query: str) -> bool:
    """另一条事件的特有词只能触发澄清，不能据此自动改选故障码。"""
    current, other = set(), set()
    for alarm in alarms:
        words = current if alarm["fault_code"] == code else other
        title = alarm["title"]
        words.update(title[i : i + 2] for i in range(len(title) - 1))
    # 离开上下文后，“告警”“异常”等通用词无法指向具体事件。
    distinctive = other - current - {"告警", "报警", "超限", "异常", "故障", "预警", "超标"}
    return bool(_OTHER.search(query)) or any(word in query for word in distinctive)


def restore_focus(data: dict[str, Any]) -> tuple[FaultCodeSource | None, int]:
    """旧版持久化记录只保存显式指定的故障码。未知来源按待核对处理。"""
    source = data.get("fault_code_source")
    if source is None and data.get("active_fault_code"):
        source = "explicit"
    if source not in (None, "explicit", "single", "priority", "ambiguous"):
        source = "ambiguous"
    hours = data.get("alarm_window_hours", 24)
    if type(hours) is not int or not 1 <= hours <= 168:
        return "ambiguous", 24
    return source, hours


def focus_label(source: Literal["single", "priority"], code: str) -> str:
    reason = "窗口内只有这一种故障码" if source == "single" else "窗口内该故障码的告警等级最高"
    return f"本轮排查重点为 {code}，{reason}。可输入其他故障码切换。"
