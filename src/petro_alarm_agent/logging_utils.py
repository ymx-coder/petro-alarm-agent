"""结构化日志与敏感字段脱敏。"""

from __future__ import annotations

import logging
import re
from typing import Any

# 连接串脱敏：协议允许驱动后缀（postgresql+psycopg/rediss/amqps），密码贪婪到最后 @ 前覆盖含 @ 密码
_URI_CRED_PATTERN = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://[^\s:/@]+:)[^\s/]*(@[^\s/@]+)")
_AUTHORIZATION_PATTERN = re.compile(
    r"(\bAuthorization\s*[:=]\s*(?:Bearer|Basic|Token|Digest|ApiKey)?\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;'\"]+)",
    re.IGNORECASE,
)
_SENSITIVE_KEYS = (
    r"password|passwd|pwd|passcode|api[_\-]?key|apikey|access[_\-]?token|"
    r"refresh[_\-]?token|id[_\-]?token|auth[_\-]?token|token|secret[_\-]?key|"
    r"client[_\-]?secret|private[_\-]?key|secret|cookie|session[_\-]?id"
)
# 键值对脱敏：key=value、key: value、JSON "key": "value"
_KEY_VALUE_PATTERN = re.compile(
    r"((?<![\w\-])[\"']?(?:" + _SENSITIVE_KEYS + r")[\"']?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;&\]}\"']+)",
    re.IGNORECASE,
)
_BARE_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}"
    r"|(?:Bearer|Basic|Token)\s+[A-Za-z0-9._\-+/=]{8,}"
    r"|eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,})",
    re.IGNORECASE,
)
_ANSI_PATTERN = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_BIDI_PATTERN = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_CONTROL_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def sanitize_log_text(text: str) -> str:
    """消毒日志文本：转义 CRLF、剥离 ANSI/双向控制符、替换孤代理与控制符，防日志伪造。"""
    cleaned = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    cleaned = _ANSI_PATTERN.sub("", cleaned)
    cleaned = _BIDI_PATTERN.sub("", cleaned)
    cleaned = cleaned.replace("\r", "\\r").replace("\n", "\\n")
    return _CONTROL_PATTERN.sub(lambda m: f"\\x{ord(m.group(0)):02x}", cleaned)


def mask_sensitive_text(text: str) -> str:
    """脱敏密钥/JWT/连接串密码/令牌，并消毒控制字符。"""
    masked = _URI_CRED_PATTERN.sub(r"\1[REDACTED]\2", text)
    masked = _AUTHORIZATION_PATTERN.sub(r"\1[REDACTED]", masked)
    masked = _KEY_VALUE_PATTERN.sub(r"\1[REDACTED]", masked)
    masked = _BARE_SECRET_PATTERN.sub("[REDACTED]", masked)
    return sanitize_log_text(masked)


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return mask_sensitive_text(super().format(record))


class _RedactingFormatterWrapper(logging.Formatter):
    """包装既有 formatter 并对其输出脱敏，保留原有格式行为。"""

    def __init__(self, base: logging.Formatter) -> None:
        super().__init__()
        self._base = base

    def format(self, record: logging.LogRecord) -> str:
        return mask_sensitive_text(self._base.format(record))


def _ensure_handler_redacting(handler: logging.Handler) -> None:
    formatter = handler.formatter
    if isinstance(formatter, (RedactingFormatter, _RedactingFormatterWrapper)):
        return
    if formatter is None:
        handler.setFormatter(
            RedactingFormatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    else:
        handler.setFormatter(_RedactingFormatterWrapper(formatter))


def setup_logging(level: str = "INFO") -> logging.Logger:
    """项目 logger 关闭 propagate；其自身/子 logger/root 既有 handler 一律装脱敏。"""
    logger = logging.getLogger("petro_alarm_agent")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            RedactingFormatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.propagate = False
    for handler in list(logger.handlers):
        _ensure_handler_redacting(handler)
    for name, candidate in list(logging.Logger.manager.loggerDict.items()):
        if name.startswith("petro_alarm_agent.") and isinstance(candidate, logging.Logger):
            for handler in list(candidate.handlers):
                _ensure_handler_redacting(handler)
    for handler in list(logging.getLogger().handlers):
        _ensure_handler_redacting(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def audit_log(logger: logging.Logger, event: str, **fields: Any) -> None:
    safe_pairs = ", ".join(f"{k}={mask_sensitive_text(str(v))}" for k, v in fields.items())
    logger.info("AUDIT[%s] %s", sanitize_log_text(str(event)), safe_pairs)
