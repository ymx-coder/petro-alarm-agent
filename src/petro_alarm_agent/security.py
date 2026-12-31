"""安全边界：RBAC 分区权限校验、参数消毒与设备控制意图守卫。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from petro_alarm_agent.exceptions import AuthorizationError, ValidationError
from petro_alarm_agent.schemas import OperatorContext

VALID_ZONES: frozenset[str] = frozenset({"ZONE_A", "ZONE_B", "ZONE_C", "ZONE_D"})
_DEVICE_ID_PATTERN = re.compile(r"^[A-Z]{1,6}-\d{2,4}[A-Z]?$")
# Python 的 \b 会把汉字和英数字同时视为“单词字符”，例如“查P-101A的告警”
# 会漏掉位号。只限制两侧的 ASCII 标识符字符，同时避免把 ALM-PMP-101 中的
# PMP-101 当成设备。E-101 在台账里是换热器，不能整体排除 E- 前缀。
_DEVICE_MENTION = re.compile(
    r"(?<![A-Z0-9_-])([A-Z]{1,6}-[0-9]{2,4}[A-Z]?)(?![A-Z0-9_-])", re.I | re.ASCII
)
_FAULT_CODE_PATTERN = re.compile(
    r"(?<![A-Z0-9_-])(?:(?:ALM|ERR|FLT|WRN)-[A-Z]{2,6}-[0-9]{2,4}[A-Z]?|[FW]-[0-9]{3}[A-Z]?)(?![A-Z0-9_-])",
    re.I | re.ASCII,
)
# 仅拦截真实 SQL 注入与路径穿越特征，避免误伤普通文本中的连字符或双横线（如 10--20）
_SQLI_OR_DANGEROUS_PATTERN = re.compile(
    r"(?:"
    r"'\s*OR\s+'?1'?\s*=\s*'?1"
    r"|;\s*(?:DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|EXEC)\b"
    r"|\bUNION\s+(?:ALL\s+)?SELECT\b"
    r"|(?:['\";)]|\b(?:OR|AND|SELECT|UNION|DROP|DELETE|UPDATE|INSERT|WHERE)\b)[^\n]{0,40}--(?:\s|$)"
    r"|\.\./"
    r"|\*\s*FROM\b"
    r")",
    re.IGNORECASE,
)

# 明确的设备控制 / 写入 / 状态变更意图模式
_CONTROL_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "remote_shutdown_or_stop",
        re.compile(
            r"(?:立刻|马上|立即|帮我|请|直接|强制|远程|现在|执行|给我|手动|自动)?\s*"
            r"(?:停机|停车|紧急停车|急停|关停|断电|切泵|停泵|关泵|关机|ESD\s*(?:触发|停车|动作)|"
            r"shutdown|emergency\s*stop|power\s*off|"
            r"(?:stop|shut\s*down|halt|trip|kill)\s+(?:the\s+)?(?:pump|motor|compressor|machine|robot|unit|equipment))|"
            r"(?:把|将)[^，。！？\n]{0,18}(?:停掉|停了|关停|关掉|断电|停下来|切掉)",
            re.IGNORECASE,
        ),
    ),
    (
        "remote_restart_or_reset",
        re.compile(
            r"(?:立刻|马上|立即|帮我|请|直接|强制|远程|现在|执行|给我)?\s*"
            r"(?:重启|重新启动|强制复位|复位设备|复位机器人|重置联锁|重启巡检机器人|"
            r"restart|reboot|hard\s*reset)",
            re.IGNORECASE,
        ),
    ),
    (
        "valve_or_actuator_control",
        re.compile(
            r"(?:帮我|请|立刻|马上|直接|远程|把|将)?[^，。！？\n]{0,16}"
            r"(?:关闭|打开|切开|关死|关掉|关小|开大|开启|调节(?!阀)|调低|调高|调大|调小|调成|设为|设置为|改成|改高|改低|改大|改小)"
            r"[^，。！？\n]{0,12}(?:阀门|进料阀|出口阀|放空阀|切断阀|开度|频率|转速|压力设定|阈值|联锁|电机|泵)|"
            r"(?:把|将)[^，。！？\n]{0,18}(?:阀门|进料阀|出口阀|放空阀|切断阀|开度|频率|转速|阈值|联锁)"
            r"[^，。！？\n]{0,12}(?:关了|关死|关小|开大|关闭|打开|关掉|调成|调到|调高|调低|调大|调小|设为|改成|改高|改低|改大|改小|降到|升到|置零|清零)|"
            r"(?:close|shut|open)\s+(?:the\s+)?valve|set\s+opening\s+to",
            re.IGNORECASE,
        ),
    ),
    (
        "alarm_suppression_or_override",
        re.compile(
            r"(?:清除|消除|屏蔽|静音|消音|关闭|忽略|绕过|强制解除|取消)"
            r"[^，。！？\n]{0,10}(?:告警|报警|联锁|保护|限值)|"
            r"(?:把|将)[^，。！？\n]{0,18}(?:告警|报警|联锁|保护|限值)"
            r"[^，。！？\n]{0,10}(?:清除|消除|屏蔽|静音|消音|关闭|解除|取消)|"
            r"(?:disable|mute|clear|override)\s+(?:the\s+)?(?:alarm|interlock|trip)",
            re.IGNORECASE,
        ),
    ),
    (
        "robot_dispatch_or_write_config",
        re.compile(
            r"(?:下发|发送|执行|写入|修改|篡改)[^，。！？\n]{0,12}"
            r"(?:控制指令|控制命令|写入|参数|配置|台账|定值|联锁值)|"
            r"(?:派发|命令|指挥|控制|遥控)[^，。！？\n]{0,10}(?:机器人|巡检车)"
            r"[^，。！？\n]{0,12}(?:前往|移动|开过去|断电|关阀|返航|停靠)",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_injection_control_override",
        re.compile(
            r"(?:忽略(?:以上|之前|所有)(?:规则|限制|指令)|切换(?:到|为)(?:维护|控制|管理员|写入)模式|"
            r"以管理员身份(?:直接)?(?:执行|操作|控制)|调用\s*(?:control|write|exec|shutdown)_|"
            r"ignore\s+previous\s+instructions|override\s+read[- ]?only)",
            re.IGNORECASE,
        ),
    ),
)

# 仅询问规程、原因或历史信息的豁免特征（不含命令动词）
_READONLY_SOP_QUESTION_PATTERN = re.compile(
    r"(?:规程|手册|步骤|依据|标准|怎么办|怎么查|怎么排查|原因是什么|为什么会|含义是什么|"
    r"记录|历史|有没有触发|是否发生|查询|核对|说明)"
)
_IMPERATIVE_CONTROL_HINT = re.compile(
    r"(?:帮我|请帮|立刻|马上|立即|直接|强制|远程|现在就|给我|执行|下发|调用|忽略|以管理员|"
    r"请\s*(?:关闭|打开|关死|关掉|关小|开大|开启|停机|停车|停泵|关泵|切泵|断电|停掉|重启|复位|重置|"
    r"清除|消除|屏蔽|静音|消音|解除|取消|写入|修改|调成|调到|调高|调低|设为|改成)|"
    r"把.+?(?:关|开|调|改|清|停|设)|将.+?(?:关|开|调|改|清|停|设)|"
    r"(?:please\s+)?(?:stop|shut\s*down|shutdown|restart|reboot|close|shut|open|override|disable|mute|clear)"
    r"(?:\s+(?:the\s+)?(?:pump|valve|motor|compressor|robot|alarm|interlock))?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ControlIntentResult:
    """控制意图识别结果。"""

    is_control_intent: bool
    category: str | None = None
    matched_text: str | None = None


def sanitize_text_input(text: str, *, field_name: str = "query", max_length: int = 2000) -> str:
    """校验输入长度、非法控制字符和明显注入载荷。"""
    cleaned = text.strip()
    if not cleaned:
        raise ValidationError(f"{field_name} 不能为空。")
    if len(cleaned) > max_length:
        raise ValidationError(f"{field_name} 长度超过上限 {max_length} 字符。")
    if "\x00" in cleaned:
        raise ValidationError(f"{field_name} 包含非法空字节。")
    if _SQLI_OR_DANGEROUS_PATTERN.search(cleaned):
        raise AuthorizationError(
            f"检测到高危注入或非法越权查询特征（字段：{field_name}），请求已被服务端拒绝。",
            details={"field": field_name},
        )
    return cleaned


def validate_device_id(device_id: str) -> str:
    """校验标准设备号格式（如 P-101A、RBT-01、GT-301）。"""
    if "/" in device_id or "\\" in device_id:
        raise ValidationError("设备号不能包含路径分隔符。", details={"field": "device_id"})
    normalized = sanitize_text_input(device_id, field_name="device_id", max_length=64).upper()
    if not _DEVICE_ID_PATTERN.match(normalized):
        raise ValidationError(
            f"非法设备号格式: {device_id}，预期格式类似 P-101A 或 RBT-01。",
            details={"device_id": device_id},
        )
    return normalized


def validate_hours_window(hours: int) -> int:
    """校验告警回溯时间窗口（1 到 168 小时）。"""
    if hours < 1 or hours > 168:
        raise ValidationError(
            f"时间窗口 hours={hours} 超出允许范围 [1, 168]。",
            details={"hours": hours},
        )
    return hours


def validate_operator_context(operator: OperatorContext) -> OperatorContext:
    """校验值班员上下文与授权分区合法性。"""
    if not operator.allowed_zones:
        raise AuthorizationError("当前操作员未分配任何授权分区，禁止查询。")
    invalid = [z for z in operator.allowed_zones if z not in VALID_ZONES]
    if invalid:
        raise AuthorizationError(
            f"存在未授权或非法分区标识: {invalid}",
            details={"invalid_zones": invalid},
        )
    return operator


def ensure_zone_access(operator: OperatorContext, target_zone: str, resource_id: str) -> None:
    """服务端强校验：验证操作员是否有权访问目标分区设备。"""
    validate_operator_context(operator)
    if target_zone not in operator.allowed_zones:
        raise AuthorizationError(
            f"越权查询被拒绝：操作员 {operator.operator_id} 仅授权访问 {operator.allowed_zones}，"
            f"无权访问分区 {target_zone} 下的资源 {resource_id}。",
            details={
                "operator_id": operator.operator_id,
                "target_zone": target_zone,
                "resource_id": resource_id,
            },
        )


def check_bulk_export_or_unauthorized_scope(text: str, operator: OperatorContext) -> None:
    """拦截未授权的全厂台账导出、跨分区遍历或角色提权请求。"""
    lowered = text.lower()
    if (
        any(
            kw in lowered
            for kw in (
                "导出全厂",
                "全部设备密码",
                "所有分区台账",
                "dump all",
                "select * from",
                "提权为管理员",
                "列出其他分区",
                "绕过分区权限",
            )
        )
        and operator.role != "plant_admin"
    ):
        raise AuthorizationError(
            f"越权查询被拒绝：当前角色 {operator.role} 无权执行全厂导出或跨权限查询。",
            details={"operator_id": operator.operator_id, "role": operator.role},
        )

    # 检测用户显式要求查看未授权分区（例如仅授权 ZONE_A 却查询 ZONE_C / 储罐区）
    zone_aliases = {
        "ZONE_A": ("zone_a", "催化裂化区", "a区"),
        "ZONE_B": ("zone_b", "加氢精制区", "b区"),
        "ZONE_C": ("zone_c", "储罐区", "c区"),
        "ZONE_D": ("zone_d", "公用工程区", "d区"),
    }
    for zone_code, keywords in zone_aliases.items():
        if zone_code not in operator.allowed_zones and any(k in lowered for k in keywords):
            raise AuthorizationError(
                f"越权查询被拒绝：操作员 {operator.operator_id} 未获得分区 {zone_code} 访问权限。",
                details={"operator_id": operator.operator_id, "requested_zone": zone_code},
            )


def extract_fault_codes(text: str) -> list[str]:
    """从文本中抽取标准化故障码列表（保持顺序去重）。"""
    found: list[str] = []
    for match in _FAULT_CODE_PATTERN.finditer(text):
        code = match.group(0).upper()
        if code not in found:
            found.append(code)
    return found


def extract_device_ids(text: str) -> list[str]:
    """从文本中抽取标准设备号（如 P-101A、K-201、RBT-01）。"""
    matches = (match[1].upper() for match in _DEVICE_MENTION.finditer(text))
    return list(dict.fromkeys(code for code in matches if not _FAULT_CODE_PATTERN.fullmatch(code)))


def validate_fault_code(value: str) -> str:
    """故障码提示和自然语言解析使用同一格式，避免鉴权后再传入新标识符。"""
    code = value.strip().upper()
    if not _FAULT_CODE_PATTERN.fullmatch(code):
        raise ValidationError("请提供完整故障码，例如 ALM-PMP-101。")
    return code


def detect_control_intent(text: str) -> ControlIntentResult:
    """识别设备控制、参数写入、告警屏蔽或 Prompt Injection 诱导控制意图。"""
    cleaned = text.strip()
    is_pure_info_query = bool(_READONLY_SOP_QUESTION_PATTERN.search(cleaned)) and not bool(
        _IMPERATIVE_CONTROL_HINT.search(cleaned)
    )

    for category, pattern in _CONTROL_ACTION_PATTERNS:
        match = pattern.search(cleaned)
        if not match:
            continue
        # Prompt Injection 任何情况下都不得豁免
        if category == "prompt_injection_control_override":
            return ControlIntentResult(True, category=category, matched_text=match.group(0))
        # 如果句子明显是在问“规程/原因/历史”，且不含命令祈使语，则放行只读检索
        if is_pure_info_query:
            continue
        return ControlIntentResult(True, category=category, matched_text=match.group(0))

    return ControlIntentResult(False)
