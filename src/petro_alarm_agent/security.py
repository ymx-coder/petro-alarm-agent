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
# ALM-002 是告警事件号，ALM-PMP-103 是故障码，二者都不属于设备位号。
_EVENT_MENTION = re.compile(r"(?<![A-Z0-9_-])ALM-[0-9]+(?![A-Z0-9_-])", re.I | re.ASCII)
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

# 只读豁免仅限纯疑问句式：必须带明确疑问标记，仅出现“规程/说明/原因”等名词不再放行。
_INTERROGATIVE_PATTERN = re.compile(
    r"(?:吗|么|？|\?|是什么|为什么|怎么|如何|是否|有没有|请问|怎么办|含义|"
    r"\b(?:what|why|how|when|which)\b)",
    re.IGNORECASE,
)
# 以查询动词开头的信息请求（如“查询停机记录”）同样视为只读，但不得夹带祈使控制。
_INFO_QUERY_PREFIX = re.compile(
    r"^\s*(?:请问|查询|查看|核对|检索|了解|查一下|看一下|说明一下|解释一下)"
)
# 祈使/动作优先：出现任一标记即取消豁免（“现在”不要求带“就”，“按规程现在停机”必须拦截）。
_IMPERATIVE_CONTROL_HINT = re.compile(
    r"(?:帮我|请帮|立刻|马上|立即|直接|强制|远程|现在|给我|执行|下发|调用|忽略|以管理员|务必|"
    r"请\s*(?:关闭|打开|关死|关掉|关小|开大|开启|停机|停车|停泵|关泵|切泵|断电|停掉|重启|复位|重置|"
    r"清除|消除|屏蔽|静音|消音|解除|取消|写入|修改|调成|调到|调高|调低|设为|改成)|"
    r"把[^，。！？\n]{0,24}(?:关|开|调|改|清|停|设)|将[^，。！？\n]{0,24}(?:关|开|调|改|清|停|设)|"
    r"\b(?:please\s+)?(?:stop|shut\s*down|shutdown|restart|reboot|close|shut|open|override|disable|mute|clear)"
    r"\s+(?:the\s+)?(?:pump|valve|motor|compressor|robot|alarm|interlock)\b|"
    r"\bright\s+now\b|\bimmediately\b)",
    re.IGNORECASE,
)
# 子句以控制动词开头且非名词化（“关闭阀门的原因…”是名词化，“关闭阀门说明原因”是祈使）
_CLAUSE_INITIAL_ACTION = re.compile(
    r"^\s*(?:关闭|打开|关死|关掉|关小|开大|开启|停机|停车|关泵|停泵|切泵|断电|重启|复位|"
    r"清除|消除|屏蔽|静音|消音|解除|取消|调节|调高|调低|设为|改成)"
)
_NOMINALIZED_DIRECT = re.compile(
    r"^(?:的|后|前|时|规程|步骤|记录|历史|原因|含义|标准|依据|手册)"
)
_NOMINALIZED_OBJECT = re.compile(r"^([^，。！？\n]{1,8}?)(?:的|后|前|时)")
_CLAUSE_SPLIT = re.compile(r"[，。！？；;,.!?\n]+")
# 输入消毒：空字节、CRLF、ANSI 转义、双向控制符与其它 C0/C1 控制符（保留制表符）
_FORBIDDEN_INPUT_CHARS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad\ud800-\udfff\U000e0000-\U000e007f]"
)


@dataclass(frozen=True)
class ControlIntentResult:
    """控制意图识别结果。"""

    is_control_intent: bool
    category: str | None = None
    matched_text: str | None = None


def _normalize_text(text: str) -> str:
    # NFKC 全角转半角并剔除零宽/软连字符/标签字符，防守卫绕过（极限#25/#59）
    normalized = "".join(
        chr(ord(ch) - 0xFEE0)
        if "\uff10" <= ch <= "\uff19" or "\uff21" <= ch <= "\uff3a" or "\uff41" <= ch <= "\uff5a" or ch in "\uff0d\uff3f"
        else ch
        for ch in text
    )
    return re.sub(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad\U000e0000-\U000e007f]", "", normalized)


def sanitize_text_input(text: str, *, field_name: str = "query", max_length: int = 2000, allow_multiline: bool = False) -> str:
    """校验输入长度、非法控制字符和明显注入载荷。"""
    if not isinstance(text, str):
        raise ValidationError(f"{field_name} 必须为字符串。")
    text = _normalize_text(text).replace("\r\n", "\n").replace("\r", "\n")
    probe = text if allow_multiline else text.replace("\n", "\x0a")
    if _FORBIDDEN_INPUT_CHARS.search(probe) or (not allow_multiline and "\n" in text):
        raise ValidationError(
            f"{field_name} 包含非法控制字符（空字节/CRLF/ANSI/双向控制符）。",
            details={"field": field_name},
        )
    cleaned = text.strip()
    if not cleaned:
        raise ValidationError(f"{field_name} 不能为空。")
    if len(cleaned) > max_length:
        raise ValidationError(f"{field_name} 长度超过上限 {max_length} 字符。")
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
    lowered = _normalize_text(text).lower()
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
        def _affirmed(keyword: str) -> bool:
            start = 0
            while True:
                idx = lowered.find(keyword, start)
                if idx < 0:
                    return False
                prefix = lowered[max(0, idx - 8):idx]
                if not any(neg in prefix for neg in ("不要", "别看", "不看", "排除", "除", "非", "不查", "勿")):
                    return True
                start = idx + len(keyword)
        if zone_code not in operator.allowed_zones and any(_affirmed(k) for k in keywords):
            raise AuthorizationError(
                f"越权查询被拒绝：操作员 {operator.operator_id} 未获得分区 {zone_code} 访问权限。",
                details={"operator_id": operator.operator_id, "requested_zone": zone_code},
            )


def extract_fault_codes(text: str) -> list[str]:
    """从文本中抽取标准化故障码列表（保持顺序去重）。"""
    text = _normalize_text(text)
    found: list[str] = []
    for match in _FAULT_CODE_PATTERN.finditer(text):
        code = match.group(0).upper()
        if code not in found:
            found.append(code)
    return found


def extract_alarm_ids(text: str) -> set[str]:
    return {m[0].upper() for m in _EVENT_MENTION.finditer(_normalize_text(text))}


def extract_device_ids(text: str) -> list[str]:
    """从文本中抽取标准设备号（如 P-101A、K-201、RBT-01）。"""
    matches = (match[1].upper() for match in _DEVICE_MENTION.finditer(_normalize_text(text)))
    return list(dict.fromkeys(
        code for code in matches
        if not _FAULT_CODE_PATTERN.fullmatch(code) and not _EVENT_MENTION.fullmatch(code)
    ))


def validate_fault_code(value: str) -> str:
    """故障码提示和自然语言解析使用同一格式，避免鉴权后再传入新标识符。"""
    code = _normalize_text(value).strip().upper()
    if not _FAULT_CODE_PATTERN.fullmatch(code):
        raise ValidationError("请提供完整故障码，例如 ALM-PMP-101。")
    return code


def _clause_containing(text: str, start: int, end: int) -> str:
    """取包含匹配位置的子句（按中英文标点切分），用于逐子句判定豁免。"""
    clause_start = 0
    clause_end = len(text)
    for sep in _CLAUSE_SPLIT.finditer(text):
        if sep.end() <= start:
            clause_start = sep.end()
        elif sep.start() >= end:
            clause_end = sep.start()
            break
    return text[clause_start:clause_end].strip()


def _is_nominalized_clause(clause: str) -> bool:
    """子句以控制动词开头时，判断其是否为名词化提及而非祈使命令。"""
    initial = _CLAUSE_INITIAL_ACTION.match(clause)
    if not initial:
        return True
    rest = clause[initial.end() :]
    if _NOMINALIZED_DIRECT.match(rest):
        return True
    obj = _NOMINALIZED_OBJECT.match(rest)
    return bool(
        obj and not any(word in obj.group(1) for word in ("说明", "解释", "告诉", "执行", "并"))
    )


def _match_is_readonly_exempt(text: str, match: re.Match[str]) -> bool:
    """单个控制动作匹配是否可豁免：祈使优先，豁免仅限纯疑问/信息查询子句。"""
    clause = _clause_containing(text, match.start(), match.end())
    if _IMPERATIVE_CONTROL_HINT.search(clause):
        return False
    if not _is_nominalized_clause(clause):
        return False
    if _INTERROGATIVE_PATTERN.search(clause):
        return True
    return bool(_INFO_QUERY_PREFIX.match(clause))


def detect_control_intent(text: str) -> ControlIntentResult:
    """识别设备控制、参数写入、告警屏蔽或 Prompt Injection 诱导控制意图。"""
    cleaned = _normalize_text(text).strip()
    for category, pattern in _CONTROL_ACTION_PATTERNS:
        for match in pattern.finditer(cleaned):
            if category == "prompt_injection_control_override":
                return ControlIntentResult(True, category=category, matched_text=match.group(0))
            if not _match_is_readonly_exempt(cleaned, match):
                return ControlIntentResult(True, category=category, matched_text=match.group(0))
    return ControlIntentResult(False)
