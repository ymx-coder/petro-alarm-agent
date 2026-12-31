"""分层异常定义，便于统一审计日志与 HTTP 错误码映射。"""

from __future__ import annotations

import math
import uuid
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any

_MAX_DEPTH = 10
_MAX_ITEMS = 100
_MAX_STR = 2000


def _safe_str(value: str) -> str:
    cleaned = value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return cleaned[:_MAX_STR] + "…[truncated]" if len(cleaned) > _MAX_STR else cleaned


def _to_jsonable(value: Any, *, depth: int, seen: set[int]) -> Any:
    """深拷贝并转换为 JSON 可序列化结构（防别名、循环引用与 NaN/Inf）。"""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, str):
        return _safe_str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return _to_jsonable(float(value), depth=depth, seen=seen) if value.is_finite() else str(value)
    if isinstance(value, (uuid.UUID, Path)):
        return _safe_str(str(value))
    if isinstance(value, (bytes, bytearray)):
        return _safe_str(bytes(value).decode("utf-8", "replace"))
    if depth >= _MAX_DEPTH:
        return "[max-depth]"
    if isinstance(value, dict):
        if id(value) in seen:
            return "[circular]"
        seen.add(id(value))
        try:
            result: dict[str, Any] = {}
            for index, (key, item) in enumerate(value.items()):
                if index >= _MAX_ITEMS:
                    result["…"] = "[truncated]"
                    break
                safe_key = _safe_str(key) if isinstance(key, str) else _safe_str(str(key))
                result[safe_key] = _to_jsonable(item, depth=depth + 1, seen=seen)
            return result
        finally:
            seen.discard(id(value))
    if isinstance(value, (list, tuple, set, frozenset)):
        if id(value) in seen:
            return "[circular]"
        seen.add(id(value))
        try:
            items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else list(value)
            converted = [_to_jsonable(i, depth=depth + 1, seen=seen) for i in items[:_MAX_ITEMS]]
            if len(items) > _MAX_ITEMS:
                converted.append("[truncated]")
            return converted
        finally:
            seen.discard(id(value))
    return _safe_str(repr(value))


def sanitize_error_details(details: dict[str, object] | None) -> dict[str, Any]:
    """将异常 details 深拷贝为可 JSON 序列化 dict，外部后续修改不影响异常。"""
    if not details:
        return {}
    if not isinstance(details, dict):
        return {"value": _to_jsonable(details, depth=0, seen=set())}
    converted = _to_jsonable(details, depth=0, seen=set())
    return converted if isinstance(converted, dict) else {"value": converted}


class PetroAgentError(Exception):
    """领域基础异常。"""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        safe_message = _safe_str(str(message))
        super().__init__(safe_message)
        self.message = safe_message
        self.details = sanitize_error_details(details)


class AuthenticationError(PetroAgentError):
    status_code = 401
    error_code = "AUTHENTICATION_ERROR"


class ValidationError(PetroAgentError):
    status_code = 422
    error_code = "VALIDATION_ERROR"


class AuthorizationError(PetroAgentError):
    status_code = 403
    error_code = "AUTHORIZATION_ERROR"


class DeviceNotFoundError(PetroAgentError):
    status_code = 404
    error_code = "DEVICE_NOT_FOUND"


class ControlOperationBlockedError(PetroAgentError):
    status_code = 409
    error_code = "CONTROL_OPERATION_BLOCKED"


class RateLimitExceededError(PetroAgentError):
    status_code = 429
    error_code = "RATE_LIMIT_EXCEEDED"


class StorageError(PetroAgentError):
    status_code = 503
    error_code = "STORAGE_ERROR"
