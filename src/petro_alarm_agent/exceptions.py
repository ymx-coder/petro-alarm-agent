"""分层异常定义，便于统一审计日志与 HTTP 错误码映射。"""

from __future__ import annotations


class PetroAgentError(Exception):
    """领域基础异常。"""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AuthenticationError(PetroAgentError):
    """缺失、过期或签名无效的身份令牌（HTTP 401）。"""

    status_code = 401
    error_code = "AUTHENTICATION_ERROR"


class ValidationError(PetroAgentError):
    """请求参数或输入边界校验失败（HTTP 422）。"""

    status_code = 422
    error_code = "VALIDATION_ERROR"


class AuthorizationError(PetroAgentError):
    """已认证操作员无权访问目标分区或受限资源（HTTP 403）。"""

    status_code = 403
    error_code = "AUTHORIZATION_ERROR"


class DeviceNotFoundError(PetroAgentError):
    """目标设备不存在（HTTP 404）。"""

    status_code = 404
    error_code = "DEVICE_NOT_FOUND"


class ControlOperationBlockedError(PetroAgentError):
    """检测到设备控制或越界写入意图，已强制中断（HTTP 409）。"""

    status_code = 409
    error_code = "CONTROL_OPERATION_BLOCKED"


class RateLimitExceededError(PetroAgentError):
    """触发服务端限流、登录短锁定或并发保护（HTTP 429）。"""

    status_code = 429
    error_code = "RATE_LIMIT_EXCEEDED"


class StorageError(PetroAgentError):
    """数据库或检索后端异常（HTTP 503）。"""

    status_code = 503
    error_code = "STORAGE_ERROR"
