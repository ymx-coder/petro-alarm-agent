"""FastAPI 只读工具与 SSE 流式排障服务（服务端 HS256 JWT 鉴权 + RBAC 分区隔离 + 限流与生产加固）。"""

from __future__ import annotations

import asyncio
import importlib.resources as importlib_resources
import json
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from petro_alarm_agent.adapters import (
    LLMClient,
    create_embedding_client,
    create_llm_client,
)
from petro_alarm_agent.agent import AlarmTroubleshootingAgent
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings, get_settings
from petro_alarm_agent.exceptions import (
    AuthenticationError,
    AuthorizationError,
    PetroAgentError,
    RateLimitExceededError,
)
from petro_alarm_agent.incidents import IncidentAction, IncidentLog, OpenIncident
from petro_alarm_agent.logging_utils import setup_logging
from petro_alarm_agent.schemas import (
    ChatRequest,
    ChatTurnResponse,
    DeviceCandidate,
    OperatorContext,
    SOPSearchHit,
    SOPSearchRequest,
)
from petro_alarm_agent.security import validate_operator_context
from petro_alarm_agent.storage import PetroRepository, create_repository, seed_offline_if_empty
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService

_seed_if_empty = seed_offline_if_empty


class _SlidingWindowRateLimiter:
    """线程安全的内存滑动窗口限流器。"""

    def __init__(self, *, max_requests: int, window_seconds: int) -> None:
        self._max_requests = max_requests
        self._window = float(window_seconds)
        self._buckets: dict[str, deque[float]] = {}
        self._lock = Lock()

    def check_and_record(self, key: str) -> None:
        if self._max_requests <= 0:
            return
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window - (now - bucket[0])))
                raise RateLimitExceededError(
                    "请求过于频繁，已触发服务端限流保护，请稍后重试。",
                    details={"retry_after_seconds": retry_after},
                )
            bucket.append(now)


class _LoginLockoutTracker:
    """登录连续失败短锁定跟踪器（按客户端 IP 与操作员账号隔离）。"""

    def __init__(self, *, threshold: int, lockout_seconds: int) -> None:
        self._threshold = threshold
        self._lockout = float(lockout_seconds)
        self._failures: dict[str, int] = {}
        self._locked_until: dict[str, float] = {}
        self._lock = Lock()

    def ensure_not_locked(self, key: str) -> None:
        if self._threshold <= 0:
            return
        now = time.monotonic()
        with self._lock:
            until = self._locked_until.get(key, 0.0)
            if until > now:
                retry_after = max(1, int(until - now))
                raise RateLimitExceededError(
                    "连续登录失败次数过多，账号登录已被临时锁定，请稍后再试。",
                    details={"retry_after_seconds": retry_after},
                )
            if until:
                self._locked_until.pop(key, None)
                self._failures.pop(key, None)

    def record_failure(self, key: str) -> None:
        if self._threshold <= 0:
            return
        now = time.monotonic()
        with self._lock:
            count = self._failures.get(key, 0) + 1
            self._failures[key] = count
            if count >= self._threshold:
                self._locked_until[key] = now + self._lockout
                self._failures[key] = 0

    def record_success(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)


@dataclass
class RuntimeTelemetry:
    """进程级可观测指标快照（支撑 /metrics 接口，区分非流 HTTP 耗时与 SSE 首包/完成耗时）。"""

    requests_total: int = 0
    chat_turns_total: int = 0
    chat_failures_total: int = 0
    auth_failures_total: int = 0
    authz_rejections_total: int = 0
    control_interrupts_total: int = 0
    total_input_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    sse_first_byte_latencies_ms: list[float] = field(default_factory=list)
    sse_complete_latencies_ms: list[float] = field(default_factory=list)

    @staticmethod
    def _append_bounded(buf: list[float], ms: float) -> None:
        buf.append(ms)
        if len(buf) > 500:
            del buf[:-500]

    def record_latency(self, ms: float) -> None:
        self._append_bounded(self.latencies_ms, ms)

    def record_sse_first_byte(self, ms: float) -> None:
        self._append_bounded(self.sse_first_byte_latencies_ms, ms)

    def record_sse_complete(self, ms: float) -> None:
        self._append_bounded(self.sse_complete_latencies_ms, ms)

    def snapshot(self) -> dict[str, Any]:
        avg_tokens = (
            round(self.total_input_tokens / self.chat_turns_total, 2)
            if self.chat_turns_total
            else 0.0
        )
        avg_latency = (
            round(sum(self.latencies_ms) / len(self.latencies_ms), 2)
            if self.latencies_ms
            else 0.0
        )
        avg_sse_first = (
            round(
                sum(self.sse_first_byte_latencies_ms) / len(self.sse_first_byte_latencies_ms), 2
            )
            if self.sse_first_byte_latencies_ms
            else 0.0
        )
        avg_sse_complete = (
            round(sum(self.sse_complete_latencies_ms) / len(self.sse_complete_latencies_ms), 2)
            if self.sse_complete_latencies_ms
            else 0.0
        )
        return {
            "requests_total": self.requests_total,
            "chat_turns_total": self.chat_turns_total,
            "chat_failures_total": self.chat_failures_total,
            "auth_failures_total": self.auth_failures_total,
            "authz_rejections_total": self.authz_rejections_total,
            "control_interrupts_total": self.control_interrupts_total,
            "avg_input_tokens_per_turn": avg_tokens,
            "avg_latency_ms": avg_latency,
            "avg_sse_first_byte_ms": avg_sse_first,
            "avg_sse_complete_ms": avg_sse_complete,
        }


class TokenIssueRequest(BaseModel):
    """操作员认证换取服务端签发 JWT 的请求体。"""

    operator_id: str = Field(..., min_length=2, max_length=64)
    passcode: str = Field(..., min_length=4, max_length=128)


class TokenIssueResponse(BaseModel):
    """JWT 签发响应。"""

    access_token: str
    token_type: str = "bearer"
    expires_in: int


class ResumeInterruptRequest(BaseModel):
    """人工工单确认后恢复中断会话请求体。"""

    session_id: str = Field(..., min_length=2, max_length=128)
    ticket_no: str = Field(..., min_length=3, max_length=64)
    note: str = Field(default="", max_length=500)


def _load_console_html() -> str:
    """加载一体化 Web 控制台页面；非 editable wheel 环境下自动回退 importlib.resources。"""
    local_file = Path(__file__).resolve().parent / "static" / "index.html"
    if local_file.is_file():
        return local_file.read_text(encoding="utf-8")
    bundled = importlib_resources.files("petro_alarm_agent.api").joinpath("static", "index.html")
    if bundled.is_file():
        return bundled.read_text(encoding="utf-8")
    raise FileNotFoundError(f"缺失 Web 控制台静态页面资源: {local_file}")


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def require_authenticated_operator(
    request: Request,
    authorization: str | None = Header(default=None),
) -> OperatorContext:
    """FastAPI 模块级鉴权依赖：从应用状态校验 HS256 Bearer JWT 并记录失败审计。"""
    auth: AuthService = request.app.state.auth_service
    audit: AuditStore = request.app.state.audit_store
    try:
        return auth.verify_bearer_token(authorization)
    except AuthenticationError as exc:
        audit.record(
            event_type="AUTH_FAILED",
            operator_id="unauthenticated",
            resource_id=request.url.path,
            request_id=getattr(request.state, "request_id", "unknown"),
            details={"reason": exc.message},
        )
        raise


OperatorDep = Annotated[OperatorContext, Depends(require_authenticated_operator)]


def create_app(
    *,
    settings: Settings | None = None,
    repository: PetroRepository | None = None,
    llm_client: LLMClient | None = None,
    audit_store: AuditStore | None = None,
    auth_service: AuthService | None = None,
    reference_time: datetime | None = None,
) -> FastAPI:
    """按服务端操作员目录确定可见分区，业务接口统一校验身份。"""
    cfg = settings or get_settings()
    logger = setup_logging(cfg.log_level)

    embedding_client = create_embedding_client(cfg)
    repo = repository or create_repository(cfg, embedding_client)
    llm = llm_client or create_llm_client(cfg)
    audit = audit_store or AuditStore(cfg.data_dir / "audit_trail.sqlite3")
    auth = auth_service or AuthService(
        secret_key=cfg.resolve_auth_secret_key(),
        ttl_seconds=cfg.auth_token_ttl_seconds,
        demo_passcode=(cfg.demo_operator_passcode if cfg.app_env == "development" else ""),
        admin_demo_passcode=(cfg.admin_demo_passcode if cfg.app_env == "development" else ""),
        operator_passcodes=cfg.resolve_operator_passcodes(),
    )
    clock = reference_time or cfg.replay_reference_time
    tool_service = ReadonlyToolService(repo, audit_store=audit, reference_time=clock)
    incidents = IncidentLog(audit.db_path, tool_service)
    agent = AlarmTroubleshootingAgent(
        settings=cfg,
        tool_service=tool_service,
        llm_client=llm,
        audit_store=audit,
    )
    telemetry = RuntimeTelemetry()
    auth_rate_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.auth_rate_limit_max_attempts,
        window_seconds=cfg.auth_rate_limit_window_seconds,
    )
    login_lockout = _LoginLockoutTracker(
        threshold=cfg.auth_lockout_threshold,
        lockout_seconds=cfg.auth_lockout_seconds,
    )
    chat_rate_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.chat_rate_limit_per_minute,
        window_seconds=60,
    )
    chat_semaphore = asyncio.Semaphore(cfg.chat_max_concurrency)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(_seed_if_empty, repo, cfg)
        app_instance.state.ready = True
        logger.info(
            "服务启动完成 | env=%s | storage=%s | llm_mode=%s | embedding_mode=%s | prompt=%s",
            cfg.app_env,
            repo.backend_name,
            llm.mode,
            embedding_client.mode,
            cfg.prompt_version,
        )
        yield
        app_instance.state.ready = False
        logger.info("服务已安全关闭。")

    is_prod = cfg.app_env == "production"
    app = FastAPI(
        title="石化园区防爆巡检机器人告警辅助排查 Agent",
        version="0.2.0",
        description="提供 HS256 JWT 鉴权、只读设备定位/状态/告警/混合规程检索与 LangGraph + SSE 人工中断流式排障服务。",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )
    app.state.ready = False
    app.state.settings = cfg
    app.state.repository = repo
    app.state.tool_service = tool_service
    app.state.agent = agent
    app.state.audit_store = audit
    app.state.auth_service = auth
    app.state.telemetry = telemetry

    @app.middleware("http")
    async def trace_and_metrics_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:10]}"
        request.state.request_id = request_id
        telemetry.requests_total += 1
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        content_type = response.headers.get("content-type", "")
        # SSE 响应耗时在流式生成器内按首包与完整结束分别统计，避免污染非流 HTTP 平均耗时
        if "text/event-stream" not in content_type:
            telemetry.record_latency(elapsed_ms)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.exception_handler(PetroAgentError)
    async def handle_domain_error(request: Request, exc: PetroAgentError) -> JSONResponse:
        headers: dict[str, str] = {}
        message = exc.message
        details: dict[str, Any] = dict(exc.details)
        if isinstance(exc, AuthenticationError):
            telemetry.auth_failures_total += 1
        elif isinstance(exc, AuthorizationError):
            telemetry.authz_rejections_total += 1
            # 403 对外脱敏，不泄露目标分区名、设备存在性或权限详情（内部审计库保留完整原文）
            message = "越权访问被拒绝：当前操作员无权访问目标资源或分区。"
            details = {}
        elif isinstance(exc, RateLimitExceededError):
            retry_after = exc.details.get("retry_after_seconds")
            if retry_after is not None:
                headers["Retry-After"] = str(retry_after)
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={
                "error_code": exc.error_code,
                "message": message,
                "details": details,
                "request_id": getattr(request.state, "request_id", "unknown"),
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("未捕获服务端异常: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "服务处理请求时发生内部异常，请联系运维人员并附带 request_id。",
                "request_id": getattr(request.state, "request_id", "unknown"),
            },
        )

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    async def console_ui() -> HTMLResponse:
        return HTMLResponse(_load_console_html())

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    async def readyz() -> dict[str, Any]:
        return {
            "ready": bool(app.state.ready),
            "replay_reference_time": clock.isoformat() if clock else None,
            "storage_backend": repo.backend_name,
            "llm_mode": llm.mode,
            "embedding_mode": embedding_client.mode,
            "prompt_version": cfg.prompt_version,
            "auth_scheme": "HS256_BEARER_JWT",
        }

    @app.get("/metrics", tags=["ops"])
    async def metrics(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if is_prod:
            operator = require_authenticated_operator(request, authorization)
            if operator.role != "plant_admin":
                raise AuthorizationError("生产环境仅允许管理员查询运行指标。")
        return {
            "service": "petro-alarm-agent",
            "storage_backend": repo.backend_name,
            "llm_mode": llm.mode,
            **telemetry.snapshot(),
        }

    @app.post("/api/v1/auth/token", response_model=TokenIssueResponse, tags=["auth"])
    async def api_issue_token(request: Request, body: TokenIssueRequest) -> TokenIssueResponse:
        client_ip = request.client.host if request.client else "unknown"
        rate_key = f"{client_ip}:{body.operator_id}"
        auth_rate_limiter.check_and_record(client_ip)
        login_lockout.ensure_not_locked(rate_key)
        try:
            # 在线程池执行 PBKDF2，避免高迭代哈希阻塞 FastAPI 异步事件循环
            token = await asyncio.to_thread(
                auth.authenticate_and_issue_token, body.operator_id, body.passcode
            )
        except AuthenticationError as exc:
            login_lockout.record_failure(rate_key)
            await asyncio.to_thread(
                audit.record,
                event_type="AUTH_FAILED",
                operator_id=body.operator_id,
                resource_id="/api/v1/auth/token",
                request_id=getattr(request.state, "request_id", "unknown"),
                details={"reason": exc.message, "client_ip": client_ip},
            )
            raise
        login_lockout.record_success(rate_key)
        return TokenIssueResponse(access_token=token, expires_in=cfg.auth_token_ttl_seconds)

    @app.get(
        "/api/v1/tools/devices/resolve",
        response_model=list[DeviceCandidate],
        tags=["readonly-tools"],
    )
    def api_resolve_device(
        request: Request,
        operator: OperatorDep,
        query: str = Query(..., min_length=1, max_length=128),
        limit: int = Query(default=5, ge=1, le=10),
    ) -> list[DeviceCandidate]:
        return tool_service.resolve_device(
            query=query,
            operator=operator,
            limit=limit,
            request_id=request.state.request_id,
        )

    # ASGI 路由前会解码路径参数。使用 path 转换器让含分隔符的非法位号
    # 同样进入统一校验并返回 422，只有明确的 status / alarms 后缀匹配。
    @app.get("/api/v1/tools/devices/{device_id:path}/status", tags=["readonly-tools"])
    def api_device_status(
        request: Request,
        device_id: str,
        operator: OperatorDep,
    ) -> dict[str, Any]:
        return tool_service.get_device_status(
            device_id=device_id,
            operator=operator,
            compact=True,
            request_id=request.state.request_id,
        )

    @app.get("/api/v1/tools/devices/{device_id:path}/alarms", tags=["readonly-tools"])
    def api_recent_alarms(
        request: Request,
        device_id: str,
        operator: OperatorDep,
        hours: int = Query(default=24, ge=1, le=168),
        limit: int | None = Query(default=None, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        return tool_service.get_recent_alarms(
            device_id=device_id,
            operator=operator,
            hours=hours,
            compact=True,
            limit=limit,
            request_id=request.state.request_id,
        )

    @app.post(
        "/api/v1/tools/sops/search",
        response_model=list[SOPSearchHit],
        tags=["readonly-tools"],
    )
    def api_search_sops(
        request: Request,
        body: SOPSearchRequest,
        operator: OperatorDep,
    ) -> list[SOPSearchHit]:
        return tool_service.search_sop(
            query=body.query,
            operator=operator,
            fault_code=body.fault_code,
            device_type=body.device_type,
            top_k=body.top_k,
            mode=body.mode,
            request_id=request.state.request_id,
        )

    def _preflight_chat_security(
        body: ChatRequest, operator: OperatorContext, request_id: str
    ) -> None:
        tool_service.validate_chat_target(
            operator=operator,
            message=body.message,
            device_hint=body.device_id_hint,
            fault_hint=body.fault_code_hint,
            session_id=body.session_id,
            request_id=request_id,
        )

    @app.post("/api/v1/chat", response_model=ChatTurnResponse, tags=["agent"])
    async def api_chat(
        request: Request,
        body: ChatRequest,
        operator: OperatorDep,
    ) -> ChatTurnResponse:
        chat_rate_limiter.check_and_record(operator.operator_id)
        try:
            async with chat_semaphore:
                turn = await asyncio.to_thread(
                    agent.invoke_turn,
                    session_id=body.session_id,
                    user_message=body.message,
                    operator=operator,
                    device_id_hint=body.device_id_hint,
                    fault_code_hint=body.fault_code_hint,
                    request_id=request.state.request_id,
                )
        except Exception:
            telemetry.chat_failures_total += 1
            raise
        telemetry.chat_turns_total += 1
        telemetry.total_input_tokens += turn.input_tokens_estimate
        if turn.interrupted:
            telemetry.control_interrupts_total += 1
        return turn

    @app.post("/api/v1/chat/stream", tags=["agent"])
    async def api_chat_stream(
        request: Request,
        body: ChatRequest,
        operator: OperatorDep,
    ) -> StreamingResponse:
        chat_rate_limiter.check_and_record(operator.operator_id)
        await asyncio.to_thread(_preflight_chat_security, body, operator, request.state.request_id)
        stream_start = time.perf_counter()

        async def event_generator() -> AsyncIterator[str]:
            first_byte_recorded = False
            terminal_recorded = False
            async with chat_semaphore:
                try:
                    async for event_name, payload in agent.stream_turn_events(
                        session_id=body.session_id,
                        user_message=body.message,
                        operator=operator,
                        device_id_hint=body.device_id_hint,
                        fault_code_hint=body.fault_code_hint,
                        request_id=request.state.request_id,
                    ):
                        if not first_byte_recorded:
                            telemetry.record_sse_first_byte(
                                (time.perf_counter() - stream_start) * 1000.0
                            )
                            first_byte_recorded = True
                        if event_name == "interrupt_required":
                            telemetry.control_interrupts_total += 1
                        if event_name == "done":
                            terminal_recorded = True
                            if payload.get("failed"):
                                telemetry.chat_failures_total += 1
                            else:
                                telemetry.chat_turns_total += 1
                                telemetry.total_input_tokens += int(
                                    payload.get("input_tokens_estimate", 0)
                                )
                        yield _format_sse(event_name, payload)
                finally:
                    if not terminal_recorded:
                        telemetry.chat_failures_total += 1
                    telemetry.record_sse_complete((time.perf_counter() - stream_start) * 1000.0)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/v1/chat/resume", response_model=ChatTurnResponse, tags=["agent"])
    def api_chat_resume(
        body: ResumeInterruptRequest,
        operator: OperatorDep,
    ) -> ChatTurnResponse:
        validate_operator_context(operator)
        return agent.resume_interrupted_session(
            session_id=body.session_id,
            operator=operator,
            ticket_no=body.ticket_no,
            note=body.note,
        )

    # 人工跟踪簿独立于 Agent、MCP 与源系统，没有设备控制或工单下发接口。
    @app.post("/api/v1/incidents", status_code=201, tags=["incidents"])
    def register_incident(body: OpenIncident, operator: OperatorDep) -> dict[str, Any]:
        return incidents.open(body, operator)

    @app.get("/api/v1/incidents", tags=["incidents"])
    def pending_incidents(
        response: Response,
        operator: OperatorDep,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0, le=10000),
    ) -> list[dict[str, Any]]:
        page, total, has_more = incidents.pending_page(operator, limit=limit, offset=offset)
        response.headers["X-Total-Count"] = str(total)
        response.headers["X-Has-More"] = "true" if has_more else "false"
        return page

    @app.get("/api/v1/incidents/{alarm_id}", tags=["incidents"])
    def get_incident(alarm_id: str, operator: OperatorDep) -> dict[str, Any]:
        return incidents.get(alarm_id, operator)

    @app.post("/api/v1/incidents/{alarm_id}/actions", tags=["incidents"])
    def update_incident(
        alarm_id: str, body: IncidentAction, operator: OperatorDep
    ) -> dict[str, Any]:
        return incidents.act(alarm_id, body, operator)

    @app.get("/api/v1/audit/events", tags=["audit"])
    def api_audit_events(
        operator: OperatorDep,
        event_type: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        validate_operator_context(operator)
        filter_op = None if operator.role == "plant_admin" else operator.operator_id
        return audit.list_events(operator_id=filter_op, event_type=event_type, limit=limit)

    return app


@lru_cache(maxsize=1)
def _default_app() -> FastAPI:
    return create_app()


def __getattr__(name: str) -> FastAPI:
    """保留 uvicorn petro_alarm_agent.api.app:app 入口，导入工厂时不触碰库或密钥。"""
    if name == "app":
        return _default_app()
    raise AttributeError(name)
