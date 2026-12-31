"""结构化日志与敏感字段脱敏。"""

from __future__ import annotations

import logging
import re
from typing import Any

_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._\-]{8,}|password=[^&\s]+)",
    re.IGNORECASE,
)


def mask_sensitive_text(text: str) -> str:
    """对日志中可能出现的密钥与令牌做脱敏处理。"""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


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
