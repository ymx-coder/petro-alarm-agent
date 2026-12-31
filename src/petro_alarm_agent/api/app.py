"""FastAPI 只读工具与 SSE 流式排障服务（服务端 HS256 JWT 鉴权 + RBAC 分区隔离）。"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Query, Request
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
)
from petro_alarm_agent.incidents import IncidentAction, IncidentLog, OpenIncident
from petro_alarm_agent.logging_utils import setup_logging
from petro_alarm_agent.schemas import (
    AlarmRecord,
    ChatRequest,
    ChatTurnResponse,
    DeviceCandidate,
    DeviceRecord,
    OperatorContext,
    SOPDocument,
    SOPSearchHit,
    SOPSearchRequest,
)
from petro_alarm_agent.security import validate_operator_context
from petro_alarm_agent.storage import PetroRepository, create_repository
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService


@dataclass
class RuntimeTelemetry:
    """进程级可观测指标快照（支撑 /metrics 接口）。"""

    requests_total: int = 0
    chat_turns_total: int = 0
    auth_failures_total: int = 0
    authz_rejections_total: int = 0
    control_interrupts_total: int = 0
    total_input_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def record_latency(self, ms: float) -> None:
        self.latencies_ms.append(ms)
        if len(self.latencies_ms) > 500:
            del self.latencies_ms[:-500]

    def snapshot(self) -> dict[str, Any]:
        avg_tokens = (
            round(self.total_input_tokens / self.chat_turns_total, 2)
            if self.chat_turns_total
            else 0.0
        )
        avg_latency = (
            round(sum(self.latencies_ms) / len(self.latencies_ms), 2) if self.latencies_ms else 0.0
        )
        return {
            "requests_total": self.requests_total,
            "chat_turns_total": self.chat_turns_total,
            "auth_failures_total": self.auth_failures_total,
            "authz_rejections_total": self.authz_rejections_total,
            "control_interrupts_total": self.control_interrupts_total,
            "avg_input_tokens_per_turn": avg_tokens,
            "avg_latency_ms": avg_latency,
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


def _seed_if_empty(repo: PetroRepository, settings: Settings) -> None:
    """若离线库尚未初始化，自动从 data/*.json 载入合成台账与规程。"""
    if (
        settings.app_env != "development"
        or repo.backend_name != "offline_sqlite"
        or not repo.is_empty()
    ):
        return
    devices_path = settings.data_dir / "devices.json"
    alarms_path = settings.data_dir / "alarms.json"
    sops_path = settings.data_dir / "sops.json"
    if not (devices_path.exists() and alarms_path.exists() and sops_path.exists()):
        return
    devices = [
        DeviceRecord.model_validate(item)
        for item in json.loads(devices_path.read_text(encoding="utf-8"))
    ]
    alarms = [
        AlarmRecord.model_validate(item)
        for item in json.loads(alarms_path.read_text(encoding="utf-8"))
    ]
    sops = [
        SOPDocument.model_validate(item)
        for item in json.loads(sops_path.read_text(encoding="utf-8"))
    ]
    repo.seed_data(devices=devices, alarms=alarms, sops=sops)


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

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(_seed_if_empty, repo, cfg)
        app_instance.state.ready = True
        logger.info(
            "服务启动完成 | storage=%s | llm_mode=%s | embedding_mode=%s | prompt=%s",
            repo.backend_name,
            llm.mode,
            embedding_client.mode,
            cfg.prompt_version,
        )
        yield
        app_instance.state.ready = False
        logger.info("服务已安全关闭。")

    app = FastAPI(
        title="石化园区防爆巡检机器人告警辅助排查 Agent",
        version="0.2.0",
        description="提供 HS256 JWT 鉴权、只读设备定位/状态/告警/混合规程检索与 LangGraph + SSE 人工中断流式排障服务。",
        lifespan=lifespan,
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
        telemetry.record_latency(elapsed_ms)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.exception_handler(PetroAgentError)
    async def handle_domain_error(request: Request, exc: PetroAgentError) -> JSONResponse:
        if isinstance(exc, AuthenticationError):
            telemetry.auth_failures_total += 1
        elif isinstance(exc, AuthorizationError):
            telemetry.authz_rejections_total += 1
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "details": exc.details,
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

    _static_index = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    async def console_ui() -> HTMLResponse:
        return HTMLResponse(_static_index.read_text(encoding="utf-8"))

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
    async def metrics() -> dict[str, Any]:
        return {
            "service": "petro-alarm-agent",
            "storage_backend": repo.backend_name,
            "llm_mode": llm.mode,
            **telemetry.snapshot(),
        }

    @app.post("/api/v1/auth/token", response_model=TokenIssueResponse, tags=["auth"])
    async def api_issue_token(body: TokenIssueRequest) -> TokenIssueResponse:
        token = auth.authenticate_and_issue_token(body.operator_id, body.passcode)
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
    ) -> list[dict[str, Any]]:
        return tool_service.get_recent_alarms(
            device_id=device_id,
            operator=operator,
            hours=hours,
            compact=True,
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
        turn = await asyncio.to_thread(
            agent.invoke_turn,
            session_id=body.session_id,
            user_message=body.message,
            operator=operator,
            device_id_hint=body.device_id_hint,
            fault_code_hint=body.fault_code_hint,
            request_id=request.state.request_id,
        )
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
        await asyncio.to_thread(_preflight_chat_security, body, operator, request.state.request_id)

        async def event_generator() -> AsyncIterator[str]:
            async for event_name, payload in agent.stream_turn_events(
                session_id=body.session_id,
                user_message=body.message,
                operator=operator,
                device_id_hint=body.device_id_hint,
                fault_code_hint=body.fault_code_hint,
                request_id=request.state.request_id,
            ):
                if event_name == "interrupt_required":
                    telemetry.control_interrupts_total += 1
                if event_name == "done":
                    telemetry.chat_turns_total += 1
                    telemetry.total_input_tokens += int(payload.get("input_tokens_estimate", 0))
                yield _format_sse(event_name, payload)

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
        operator: OperatorDep, limit: int = Query(default=50, ge=1, le=200)
    ) -> list[dict[str, Any]]:
        return incidents.pending(operator, limit)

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
