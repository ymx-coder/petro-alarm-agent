"""结构化日志与敏感字段脱敏。"""

from __future__ import annotations

import logging
import re
from typing import Any

# 连接串 user:pass@ 形式单独脱敏密码段，保留协议与主机便于排查
_URI_CRED_PATTERN = re.compile(
    r"((?:postgres(?:ql)?|mysql|redis|amqp|mongodb(?:\+srv)?|https?)://[^\s:/@]+:)[^\s/@]+(@)",
    re.IGNORECASE,
)

# 覆盖 API Key、Bearer/Basic 头、裸 JWT 及常见口令/密钥键值对
_SECRET_PATTERN = re.compile(
    r"("
    r"sk-[A-Za-z0-9_\-]{8,}"
    r"|Bearer\s+[A-Za-z0-9._\-]{8,}"
    r"|Basic\s+[A-Za-z0-9+/=]{6,}"
    r"|eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}"
    r"|(?:password|passcode|api_key|apikey|secret_key)=[^&\s,;'\"]+"
    r")",
    re.IGNORECASE,
)


def mask_sensitive_text(text: str) -> str:
    """对日志中可能出现的密钥、JWT、连接串密码与令牌做脱敏处理。"""
    masked = _URI_CRED_PATTERN.sub(r"\1[REDACTED]\2", text)
    return _SECRET_PATTERN.sub("[REDACTED]", masked)


class RedactingFormatter(logging.Formatter):
    """在格式化阶段自动脱敏敏感凭证。"""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return mask_sensitive_text(rendered)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """初始化项目统一日志器。"""
    logger = logging.getLogger("petro_alarm_agent")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = RedactingFormatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def audit_log(logger: logging.Logger, event: str, **fields: Any) -> None:
    """记录安全与工具调用审计事件。"""
    safe_pairs = ", ".join(f"{k}={mask_sensitive_text(str(v))}" for k, v in fields.items())
    logger.info("AUDIT[%s] %s", event, safe_pairs)
