"""FastAPI 只读工具与 SSE 流式排障服务（服务端 HS256 JWT 鉴权 + RBAC 分区隔离 + 限流与生产加固）。"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import importlib.resources as importlib_resources
import ipaddress
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.datastructures import Headers as StarletteHeaders
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from petro_alarm_agent.adapters import (
    LLMClient,
    create_embedding_client,
    create_llm_client,
)
from petro_alarm_agent.agent import AlarmTroubleshootingAgent
from petro_alarm_agent.api.streaming import OwnedStreamingResponse
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings, get_settings, parse_trusted_proxies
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
    """线程安全的内存滑动窗口限流器（带 TTL 淘汰与键数上限，防字典无限增长）。"""

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: int,
        max_keys: int = 10000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_requests = max_requests
        self._window = float(window_seconds)
        self._max_keys = max(1, max_keys)
        self._clock = clock
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()
        self._calls = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._buckets)

    def _prune_expired(self, cutoff: float) -> None:
        expired = [k for k, b in self._buckets.items() if not b or b[-1] <= cutoff]
        for key in expired:
            del self._buckets[key]

    def check_and_record(self, key: str) -> None:
        if self._max_requests <= 0:
            return
        now = self._clock()
        cutoff = now - self._window
        with self._lock:
            self._calls += 1
            if self._calls % 128 == 0 or len(self._buckets) > self._max_keys:
                self._prune_expired(cutoff)
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self._max_keys:
                    self._prune_expired(cutoff)
                if len(self._buckets) >= self._max_keys:
                    # 不淘汰窗口内活跃桶（会重置配额）；新键 fail-closed（极限#4）
                    raise RateLimitExceededError(
                        "请求过于频繁，已触发服务端限流保护，请稍后重试。",
                        details={"retry_after_seconds": 1},
                    )
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window - (now - bucket[0])) + 1)
                raise RateLimitExceededError(
                    "请求过于频繁，已触发服务端限流保护，请稍后重试。",
                    details={"retry_after_seconds": retry_after},
                )
            bucket.append(now)

    def try_record(self, key: str) -> bool:
        """限流内记录并返回 True，超限返回 False（用于审计采样，不抛错）。"""
        try:
            self.check_and_record(key)
        except RateLimitExceededError:
            return False
        return True


def _record_pair(
    first: _SlidingWindowRateLimiter, first_key: str,
    second: _SlidingWindowRateLimiter, second_key: str,
) -> None:
    # 双维度原子判定：任一超限都不扣另一维度配额（极限#10）
    if first._max_requests <= 0 and second._max_requests <= 0:
        return
    limiters = sorted({id(first): first, id(second): second}.values(), key=id)
    for lim in limiters:
        lim._lock.acquire()
    try:
        now = first._clock()
        planned: list[tuple[_SlidingWindowRateLimiter, str]] = []
        for lim, key in ((first, first_key), (second, second_key)):
            if lim._max_requests <= 0:
                continue
            cutoff = now - lim._window
            bucket = lim._buckets.get(key)
            if bucket is None:
                lim._prune_expired(cutoff)
                if len(lim._buckets) >= lim._max_keys:
                    raise RateLimitExceededError(
                        "请求过于频繁，已触发服务端限流保护，请稍后重试。",
                        details={"retry_after_seconds": 1},
                    )
                bucket = deque()
                lim._buckets[key] = bucket
            else:
                lim._buckets.move_to_end(key)
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= lim._max_requests:
                retry = max(1, int(lim._window - (now - bucket[0])) + 1)
                raise RateLimitExceededError(
                    "请求过于频繁，已触发服务端限流保护，请稍后重试。",
                    details={"retry_after_seconds": retry},
                )
            planned.append((lim, key))
        for lim, key in planned:
            lim._buckets[key].append(now)
    finally:
        for lim in reversed(limiters):
            lim._lock.release()


@dataclass
class _LockoutState:
    failures: int = 0
    inflight: int = 0
    locked_until: float = 0.0
    last_seen: float = 0.0


@dataclass(frozen=True)
class _LoginReservation:
    """预占的登录尝试：PBKDF2 执行前已占名额，消除检查-执行间 TOCTOU。"""

    specs: tuple[tuple[str, int, bool], ...]  # (key, threshold, clear_on_success)


class _LoginLockoutTracker:
    """登录失败锁定跟踪器：operator/IP 双维度、预占计数、失败 TTL 与键数上限。"""

    def __init__(
        self,
        *,
        threshold: int,
        lockout_seconds: int,
        failure_ttl_seconds: float | None = None,
        max_keys: int = 10000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = threshold
        self._lockout = float(lockout_seconds)
        self._failure_ttl = (
            float(failure_ttl_seconds)
            if failure_ttl_seconds is not None
            else max(float(lockout_seconds), 900.0)
        )
        self._max_keys = max(1, max_keys)
        self._clock = clock
        self._states: OrderedDict[str, _LockoutState] = OrderedDict()
        self._lock = Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._states)

    def _evict_reclaimable(self, now: float) -> None:
        reclaimable: list[str] = []
        for k, st in self._states.items():
            self._refresh(st, now)
            if st.inflight == 0 and st.locked_until <= now and st.failures == 0:
                reclaimable.append(k)
        for k in reclaimable:
            del self._states[k]

    def _state_for(self, key: str, now: float) -> _LockoutState:
        state = self._states.get(key)
        if state is not None:
            self._states.move_to_end(key)
            return state
        if len(self._states) >= self._max_keys:
            # 优先回收所有无在途、未锁定且无失败计数的空壳/已过期条目
            self._evict_reclaimable(now)
            if len(self._states) >= self._max_keys:
                # 不淘汰锁定/在途/未过期失败状态（极限#3）；新键 fail-closed
                raise RateLimitExceededError(
                    "登录尝试过于频繁，请稍后再试。",
                    details={"retry_after_seconds": 1},
                )
        state = _LockoutState(last_seen=now)
        self._states[key] = state
        return state

    def _refresh(self, state: _LockoutState, now: float) -> None:
        if state.locked_until and state.locked_until <= now:
            state.locked_until = 0.0
            state.failures = 0
        elif (
            not state.locked_until
            and state.failures
            and now - state.last_seen > self._failure_ttl
        ):
            state.failures = 0

    def begin_attempt(
        self, specs: list[tuple[str, int, bool]]
    ) -> _LoginReservation:
        """锁内先只读检查全部维度，确认均未锁定且有容量后才原子创建与预占。"""
        active_specs = tuple(spec for spec in specs if spec[1] > 0)
        if not active_specs:
            return _LoginReservation(specs=())
        now = self._clock()
        with self._lock:
            missing_keys: list[str] = []
            seen_missing: set[str] = set()
            planned_inflight: dict[str, int] = {}
            for key, threshold, _clear in active_specs:
                planned = planned_inflight.get(key, 0)
                state = self._states.get(key)
                if state is not None:
                    self._refresh(state, now)
                    if state.locked_until > now:
                        raise RateLimitExceededError(
                            "连续登录失败次数过多，账号登录已被临时锁定，请稍后再试。",
                            details={
                                "retry_after_seconds": max(1, int(state.locked_until - now) + 1)
                            },
                        )
                    if state.failures + state.inflight + planned >= threshold:
                        raise RateLimitExceededError(
                            "登录尝试过于频繁，账号登录已被临时锁定，请稍后再试。",
                            details={"retry_after_seconds": 1},
                        )
                else:
                    if planned >= threshold:
                        raise RateLimitExceededError(
                            "登录尝试过于频繁，账号登录已被临时锁定，请稍后再试。",
                            details={"retry_after_seconds": 1},
                        )
                    if key not in seen_missing:
                        seen_missing.add(key)
                        missing_keys.append(key)
                planned_inflight[key] = planned + 1

            if missing_keys and len(self._states) + len(missing_keys) > self._max_keys:
                self._evict_reclaimable(now)
                if len(self._states) + len(missing_keys) > self._max_keys:
                    raise RateLimitExceededError(
                        "登录尝试过于频繁，请稍后再试。",
                        details={"retry_after_seconds": 1},
                    )

            for key in missing_keys:
                self._states[key] = _LockoutState(last_seen=now)
            for key, _threshold, _clear in active_specs:
                state = self._states[key]
                self._states.move_to_end(key)
                state.inflight += 1
                state.last_seen = now
        return _LoginReservation(specs=active_specs)

    def complete_attempt(self, reservation: _LoginReservation, *, success: bool) -> None:
        now = self._clock()
        with self._lock:
            for key, threshold, clear_on_success in reservation.specs:
                state = self._states.get(key)
                if state is None:
                    continue
                state.inflight = max(0, state.inflight - 1)
                state.last_seen = now
                if success:
                    if clear_on_success:
                        state.failures = 0
                        state.locked_until = 0.0
                    if state.inflight == 0 and state.failures == 0 and state.locked_until <= now:
                        self._states.pop(key, None)
                else:
                    state.failures += 1
                    if state.failures >= threshold:
                        state.locked_until = now + self._lockout
                        state.failures = 0

    def release_attempt(self, reservation: _LoginReservation) -> None:
        """非认证类异常时仅释放预占，不计失败；空壳条目立即回收。"""
        now = self._clock()
        with self._lock:
            for key, _threshold, _clear in reservation.specs:
                state = self._states.get(key)
                if state is not None:
                    state.inflight = max(0, state.inflight - 1)
                    if state.inflight == 0 and state.failures == 0 and state.locked_until <= now:
                        self._states.pop(key, None)

    # 兼容旧单键接口
    def ensure_not_locked(self, key: str) -> None:
        if self._threshold <= 0:
            return
        now = self._clock()
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return
            self._refresh(state, now)
            if state.locked_until > now:
                raise RateLimitExceededError(
                    "连续登录失败次数过多，账号登录已被临时锁定，请稍后再试。",
                    details={"retry_after_seconds": max(1, int(state.locked_until - now) + 1)},
                )

    def record_failure(self, key: str) -> None:
        if self._threshold <= 0:
            return
        reservation = _LoginReservation(specs=((key, self._threshold, True),))
        with self._lock:
            self._state_for(key, self._clock()).inflight += 1
        self.complete_attempt(reservation, success=False)

    def record_success(self, key: str) -> None:
        with self._lock:
            self._states.pop(key, None)


class _AsyncConcurrencyGate:
    """实际并发计数门：排队超时 429，名额仅在工作真正结束时释放。"""

    def __init__(self, *, max_concurrency: int, queue_timeout_seconds: float) -> None:
        self._max = max(1, max_concurrency)
        self._timeout = float(queue_timeout_seconds)
        self._active = 0
        self._waiters: deque[asyncio.Future[None]] = deque()
        self._lock = threading.Lock()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    async def acquire(self, timeout: float | None = None) -> None:
        wait_timeout = self._timeout if timeout is None else timeout
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._active < self._max and not self._waiters:
                self._active += 1
                return
            waiter: asyncio.Future[None] = loop.create_future()
            self._waiters.append(waiter)
        try:
            await asyncio.wait_for(asyncio.shield(waiter), timeout=wait_timeout)
        except TimeoutError:
            self._cancel_waiter(waiter)
            raise RateLimitExceededError(
                "服务并发已满，排队超时，请稍后重试。",
                details={"retry_after_seconds": 1},
            ) from None
        except asyncio.CancelledError:
            self._cancel_waiter(waiter)
            raise

    def _cancel_waiter(self, waiter: asyncio.Future[None]) -> None:
        with self._lock:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            elif waiter.done() and not waiter.cancelled():
                # 名额已转移给本等待者但其已超时/取消：把名额还给下一位
                self._release_locked()

    def _release_locked(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return
        self._active = max(0, self._active - 1)

    def release(self) -> None:
        with self._lock:
            self._release_locked()


def _client_ip(request: Request, trusted_networks: tuple[Any, ...] = ()) -> str:
    """解析客户端 IP：默认不采信转发头，仅直连对端为可信代理时才解析 XFF 链。"""
    peer = request.client.host if request.client else "unknown"
    if not trusted_networks:
        return peer
    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return peer

    def _norm(ip: Any) -> Any:
        mapped = getattr(ip, "ipv4_mapped", None)
        return mapped if mapped is not None else ip

    peer_ip = _norm(peer_ip)

    def is_trusted(ip: Any) -> bool:
        ip = _norm(ip)
        return any(ip.version == net.version and ip in net for net in trusted_networks)

    if not is_trusted(peer_ip):
        return peer
    getlist = getattr(request.headers, "getlist", None)
    if callable(getlist):
        forwarded = ",".join(v for v in getlist("x-forwarded-for") if v is not None)
    else:
        forwarded = request.headers.get("x-forwarded-for", "")
    if not forwarded or not forwarded.strip():
        return str(peer_ip)

    current: Any = peer_ip
    for raw_item in reversed(forwarded.split(",")):
        if not is_trusted(current):
            break
        item = raw_item.strip()
        if not item:
            # 不可信边界（空项）：停止向左回溯，绝不采信左侧伪造 IP
            return str(peer_ip)
        candidate = item
        if candidate.startswith("[") and "]" in candidate:
            host_part, _, rest = candidate[1:].partition("]")
            if not rest or (rest.startswith(":") and rest[1:].isdigit()):
                candidate = host_part
        elif candidate.count(":") == 1 and "." in candidate:
            host_part, port_part = candidate.rsplit(":", 1)
            if port_part.isdigit():
                candidate = host_part
        try:
            parsed = _norm(ipaddress.ip_address(candidate))
        except ValueError:
            # 不可信边界（畸形项/unknown）：立即停止向左回溯，绝不跳过采信左侧伪造地址
            return str(peer_ip)
        current = parsed
    return str(current)


def _audit_best_effort(
    audit: AuditStore, logger: logging.Logger, **kwargs: Any
) -> bool:
    """审计写入失败只记日志，绝不掩盖认证结果（401 不变 500、成功不被审计拖垮）。"""
    try:
        audit.record(**kwargs)
    except Exception as exc:  # noqa: BLE001 - 审计失败必须与认证结果隔离
        logger.warning("审计写入失败（已隔离，不影响认证结果）: %s", exc)
        return False
    return True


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
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    latencies_ms: list[float] = field(default_factory=list)
    sse_first_byte_latencies_ms: list[float] = field(default_factory=list)
    sse_complete_latencies_ms: list[float] = field(default_factory=list)

    @staticmethod
    def _append_bounded(buf: list[float], ms: float) -> None:
        buf.append(ms)
        if len(buf) > 500:
            del buf[:-500]

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + amount)

    def record_latency(self, ms: float) -> None:
        with self._lock:
            self._append_bounded(self.latencies_ms, ms)

    def record_sse_first_byte(self, ms: float) -> None:
        with self._lock:
            self._append_bounded(self.sse_first_byte_latencies_ms, ms)

    def record_sse_complete(self, ms: float) -> None:
        with self._lock:
            self._append_bounded(self.sse_complete_latencies_ms, ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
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

    @field_validator("operator_id", mode="before")
    @classmethod
    def _strip_operator_id(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value
    # passcode 不 strip：首尾空格是口令的一部分，与配置校验口径一致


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

    @field_validator("session_id", "ticket_no", "note", mode="before")
    @classmethod
    def _strip_fields(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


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
    rendered = json.dumps(data, ensure_ascii=False, default=str)
    rendered = rendered.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return f"event: {event}\ndata: {rendered}\n\n"


def require_authenticated_operator(
    request: Request,
    authorization: str | None = Header(default=None),
) -> OperatorContext:
    """FastAPI 模块级鉴权依赖：校验 HS256 Bearer JWT，失败审计限流且失败隔离。"""
    auth: AuthService = request.app.state.auth_service
    audit: AuditStore = request.app.state.audit_store
    try:
        return auth.verify_bearer_token(authorization)
    except AuthenticationError as exc:
        trusted = getattr(request.app.state, "trusted_proxy_networks", ())
        client_ip = _client_ip(request, trusted)
        limiter = getattr(request.app.state, "unauth_audit_limiter", None)
        # 未认证审计按 IP 限流采样，坏令牌洪泛不能打爆审计库；审计失败不掩盖 401
        if limiter is None or limiter.try_record(f"unauth-audit:{client_ip}"):
            _audit_best_effort(
                audit,
                logging.getLogger("petro_alarm_agent.api"),
                event_type="AUTH_FAILED",
                operator_id="unauthenticated",
                resource_id=request.url.path,
                request_id=getattr(request.state, "request_id", "unknown"),
                details={
                    "reason": exc.message,
                    "client_ip": client_ip,
                    "identity_verified": False,
                },
            )
        raise


OperatorDep = Annotated[OperatorContext, Depends(require_authenticated_operator)]


# ---------------------------------------------------------------------------
# 99：/readyz 真查。旧实现只回 lifespan 标志，存储断了、盘不可写、显式配置的
# LLM/embedding 被静默降级时仍报 ready。现分项真查，关键项失败回 503；
# 明细只给模式/后端/错误类型，不回绝对路径与异常原文（未鉴权端点防泄漏）。
# LLM/embedding 只核对配置模式与实际模式一致性，不在探针里发真实模型请求
# （耗配额且把上游抖动放大成摘流）；auto 下的离线回退是设计内降级，标
# degraded 但不摘流，显式配置与实际不符才是关键失败。
# ---------------------------------------------------------------------------


def _check(status: str, critical: bool, detail: str) -> dict[str, Any]:
    return {"status": status, "critical": critical, "detail": detail}


def _probe_storage(repo: PetroRepository) -> dict[str, Any]:
    backend = getattr(repo, "backend_name", "unknown")
    try:
        ping = getattr(repo, "ping", None)
        if callable(ping):
            if ping() is False:
                return _check("error", True, f"backend={backend} ping failed")
        else:
            # 无 ping 的仓库实现：用一次真实读查询验连通，抛错即不就绪
            repo.is_empty()
    except Exception as exc:  # noqa: BLE001 - 探针须把一切存储故障收敛为分项状态
        return _check("error", True, f"backend={backend} error={type(exc).__name__}")
    return _check("ok", True, f"backend={backend}")


def _probe_audit(audit: AuditStore) -> dict[str, Any]:
    db_path = Path(audit.db_path)
    if not db_path.is_file():
        return _check("error", True, "audit db missing")
    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        try:
            conn.execute("SELECT 1 FROM audit_events LIMIT 1").fetchone()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return _check("error", True, f"audit db error={type(exc).__name__}")
    return _check("ok", True, "audit db readable")


def _probe_writable(labelled_dirs: list[tuple[str, Path]]) -> dict[str, Any]:
    """落盘可写真查：逐目录建临时文件写入并 fsync 后删除，不只看权限位。"""
    seen: set[str] = set()
    for label, directory in labelled_dirs:
        key = str(directory)
        if key in seen:
            continue
        seen.add(key)
        if not directory.is_dir():
            return _check("error", True, f"{label} is not a directory")
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=directory, prefix=".readyz-", delete=True
            ) as handle:
                handle.write(b"readyz")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            return _check("error", True, f"{label} not writable: {type(exc).__name__}")
    return _check("ok", True, "writable: " + ",".join(label for label, _ in labelled_dirs))


def _mode_check(
    *,
    configured: str,
    actual: str,
    expected: dict[str, tuple[str, ...]],
    degraded_actual: tuple[str, ...],
    degraded: bool = False,
) -> dict[str, Any]:
    detail = f"configured={configured} actual={actual or 'unknown'}"
    known = tuple(prefix for prefixes in expected.values() for prefix in prefixes)
    known += degraded_actual
    if not actual or not actual.startswith(known):
        return _check("error", True, detail + " unrecognized mode")
    if configured == "auto":
        if degraded or actual.startswith(degraded_actual):
            return _check("degraded", False, detail + " offline fallback")
        return _check("ok", True, detail)
    prefixes = expected.get(configured, ())
    if not actual.startswith(prefixes):
        return _check("error", True, detail + " mode mismatch")
    if degraded:
        return _check("degraded", False, detail + " last synthesis fell back offline")
    return _check("ok", True, detail)


def _collect_ready_checks(
    *,
    lifecycle_ready: bool,
    cfg: Settings,
    repo: PetroRepository,
    audit: AuditStore,
    llm: LLMClient,
    embedding_client: Any,
) -> dict[str, dict[str, Any]]:
    labelled_dirs: list[tuple[str, Path]] = [
        ("data_dir", Path(cfg.data_dir)),
        ("audit_dir", Path(audit.db_path).parent),
    ]
    if getattr(repo, "backend_name", "") == "offline_sqlite" or cfg.storage_backend == "offline":
        labelled_dirs.append(("offline_db_dir", Path(cfg.offline_db_path).parent))
    if cfg.session_db_path is not None:
        labelled_dirs.append(("session_db_dir", Path(cfg.session_db_path).parent))
    llm_actual = str(getattr(llm, "mode", "") or "")
    readiness_mode = getattr(llm, "readiness_synthesis_mode", getattr(llm, "last_synthesis_mode", ""))
    llm_degraded = str(readiness_mode or "").endswith("fallback")
    embedding_actual = str(getattr(embedding_client, "mode", "") or "")
    return {
        "lifecycle": _check(
            "ok" if lifecycle_ready else "error",
            True,
            "startup complete" if lifecycle_ready else "startup not complete",
        ),
        "storage": _probe_storage(repo),
        "audit": _probe_audit(audit),
        "persistence": _probe_writable(labelled_dirs),
        "llm": _mode_check(
            configured=cfg.llm_mode,
            actual=llm_actual,
            expected={
                "mock": ("offline_schema_router",),
                "openai": ("openai_compatible",),
            },
            degraded_actual=("offline_schema_router",),
            degraded=llm_degraded,
        ),
        "embedding": _mode_check(
            configured=cfg.embedding_mode,
            actual=embedding_actual,
            expected={
                "offline": ("offline_lsa",),
                "openai": ("openai_compatible",),
                "local_bge": ("local_bge",),
            },
            degraded_actual=("offline_lsa",),
        ),
    }


async def _read_limited_body(chunks: AsyncIterator[bytes], limit: int) -> bytes | None:
    """Collect ordinary request chunks without copying the growing prefix."""
    body = bytearray()
    async for chunk in chunks:
        if len(body) + len(chunk) > limit:
            return None
        body.extend(chunk)
    return bytes(body)


def _run_in_chat_executor(
    executor: ThreadPoolExecutor, func: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> asyncio.Future[Any]:
    """在专用 chat 线程池中运行同步任务（保留 ContextVar 上下文，不占用事件循环默认线程池）。"""
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    call = functools.partial(ctx.run, func, *args, **kwargs)
    return loop.run_in_executor(executor, call)


class _TraceAndMetricsMiddleware:
    """纯 ASGI 请求追踪、体积上限、安全响应头与指标统计中间件（避免 BaseHTTPMiddleware 干扰流式响应 CancelScope）。"""

    def __init__(self, app: ASGIApp, telemetry: RuntimeTelemetry) -> None:
        self._app = app
        self._telemetry = telemetry

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request_id = f"req-{uuid.uuid4().hex}"
        scope.setdefault("state", {})["request_id"] = request_id
        self._telemetry.inc("requests_total")
        start = time.perf_counter()

        downstream_receive = receive
        if scope.get("method", "").upper() in {"POST", "PUT", "PATCH"}:
            limit = 262144
            req_headers = StarletteHeaders(scope=scope)
            declared = req_headers.get("content-length")
            too_big = False
            if declared is not None:
                try:
                    too_big = int(declared) > limit
                except ValueError:
                    too_big = True
            if too_big:
                resp = JSONResponse(
                    status_code=413,
                    content={
                        "error_code": "PAYLOAD_TOO_LARGE",
                        "message": "请求体超过大小上限。",
                        "request_id": request_id,
                    },
                )
                await resp(scope, receive, send)
                return

            chunks: list[bytes] = []
            total = 0
            disconnected = False
            while True:
                message = await receive()
                msg_type = message.get("type")
                if msg_type == "http.disconnect":
                    disconnected = True
                    break
                if msg_type == "http.request":
                    chunk = message.get("body", b"")
                    total += len(chunk)
                    if total > limit:
                        resp = JSONResponse(
                            status_code=413,
                            content={
                                "error_code": "PAYLOAD_TOO_LARGE",
                                "message": "请求体超过大小上限。",
                                "request_id": request_id,
                            },
                        )
                        await resp(scope, receive, send)
                        return
                    chunks.append(chunk)
                    if not message.get("more_body", False):
                        break

            body_bytes = b"".join(chunks)
            body_sent = False

            async def replay_receive() -> Message:
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {
                        "type": "http.request",
                        "body": body_bytes,
                        "more_body": False,
                    }
                if disconnected:
                    return {"type": "http.disconnect"}
                return await receive()

            downstream_receive = replay_receive

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                headers = MutableHeaders(scope=message)
                content_type = headers.get("content-type", "")
                # SSE 响应耗时在流式生成器内按首包与完整结束分别统计，避免污染非流 HTTP 平均耗时
                if "text/event-stream" not in content_type:
                    self._telemetry.record_latency(elapsed_ms)
                headers["X-Request-ID"] = request_id
                headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault(
                    "Content-Security-Policy", "frame-ancestors 'none'; base-uri 'self'"
                )
                headers.setdefault("Referrer-Policy", "no-referrer")
            await send(message)

        await self._app(scope, downstream_receive, send_with_headers)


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
    trusted_proxy_networks = parse_trusted_proxies(cfg.trusted_proxies)
    # 登录限流 operator/IP 分别计数：IP 阈值放宽 5 倍，避免 NAT 共享出口误伤整片用户
    auth_operator_rate_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.auth_rate_limit_max_attempts,
        window_seconds=cfg.auth_rate_limit_window_seconds,
    )
    auth_ip_rate_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.auth_rate_limit_max_attempts * 5,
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
    chat_ip_rate_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.chat_rate_limit_per_minute * 5,
        window_seconds=60,
    )
    chat_gate = _AsyncConcurrencyGate(
        max_concurrency=cfg.chat_max_concurrency,
        queue_timeout_seconds=cfg.chat_queue_timeout_seconds,
    )
    api_rate_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.api_rate_limit_per_minute,
        window_seconds=60,
    )
    api_ip_rate_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.api_rate_limit_per_minute * 5,
        window_seconds=60,
    )
    api_semaphore = threading.BoundedSemaphore(cfg.api_max_concurrency)
    unauth_audit_limiter = _SlidingWindowRateLimiter(
        max_requests=cfg.unauth_audit_rate_limit_per_minute,
        window_seconds=60,
    )

    chat_executor = ThreadPoolExecutor(
        max_workers=max(4, cfg.chat_max_concurrency), thread_name_prefix="chat-worker"
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        try:
            import anyio

            anyio.to_thread.current_default_thread_limiter().total_tokens = max(
                4, cfg.api_max_concurrency
            )
        except Exception:
            pass
        try:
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
        finally:
            app_instance.state.ready = False
            try:
                repo.close()
            finally:
                chat_executor.shutdown(wait=False)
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
    app.state.trusted_proxy_networks = trusted_proxy_networks
    app.state.unauth_audit_limiter = unauth_audit_limiter
    app.state.chat_gate = chat_gate
    app.state.chat_executor = chat_executor
    app.state.api_semaphore = api_semaphore
    app.state.login_lockout = login_lockout

    app.add_middleware(_TraceAndMetricsMiddleware, telemetry=telemetry)

    _SENSITIVE_FIELD_NAMES = {
        "passcode",
        "password",
        "passwd",
        "pwd",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "token",
        "secret",
        "secret_key",
        "authorization",
        "cookie",
    }

    def _redact_validation_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (
                    "[REDACTED]"
                    if isinstance(key, str) and key.strip().lower() in _SENSITIVE_FIELD_NAMES
                    else _redact_validation_value(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [_redact_validation_value(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """422 响应脱敏：口令等敏感字段的 input 回显一律抹除。"""
        errors: list[dict[str, Any]] = []
        for error in exc.errors():
            item = dict(error)
            loc = item.get("loc") or ()
            if loc and isinstance(loc[-1], str) and loc[-1].strip().lower() in _SENSITIVE_FIELD_NAMES:
                item["input"] = "[REDACTED]"
            elif "input" in item:
                item["input"] = _redact_validation_value(item["input"])
            if "ctx" in item:
                item["ctx"] = _redact_validation_value(item["ctx"])
            errors.append(item)
        return JSONResponse(status_code=422, content={"detail": errors})

    def api_guard(request: Request, operator: OperatorDep) -> Iterator[bool]:
        """非 chat 业务接口统一限流（operator/IP 分别计数）与并发上限。"""
        client_ip = _client_ip(request, trusted_proxy_networks)
        _record_pair(api_rate_limiter, f"api:op:{operator.operator_id}", api_ip_rate_limiter, f"api:ip:{client_ip}")
        if not api_semaphore.acquire(blocking=False):
            raise RateLimitExceededError(
                "服务并发已满，请稍后重试。",
                details={"retry_after_seconds": 1},
            )
        try:
            yield True
        finally:
            api_semaphore.release()


    @app.exception_handler(PetroAgentError)
    async def handle_domain_error(request: Request, exc: PetroAgentError) -> JSONResponse:
        headers: dict[str, str] = {}
        message = exc.message
        details: dict[str, Any] = dict(exc.details)
        if isinstance(exc, AuthenticationError):
            telemetry.inc("auth_failures_total")
        elif isinstance(exc, AuthorizationError):
            telemetry.inc("authz_rejections_total")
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

    readyz_limiter = _SlidingWindowRateLimiter(max_requests=30, window_seconds=60)

    @app.get("/readyz", tags=["ops"])
    async def readyz(request: Request) -> JSONResponse:
        readyz_limiter.check_and_record(f"readyz:{_client_ip(request, trusted_proxy_networks)}")
        # 99：分项真查（存储连通/审计可读/落盘可写/LLM 与 embedding 模式），
        # 关键项失败回 503 供编排摘流；探针含磁盘与 DB IO，放线程池不堵事件循环。
        checks = await asyncio.to_thread(
            _collect_ready_checks,
            lifecycle_ready=bool(app.state.ready),
            cfg=cfg,
            repo=repo,
            audit=audit,
            llm=llm,
            embedding_client=embedding_client,
        )
        ready = all(
            check["status"] == "ok" for check in checks.values() if check["critical"]
        )
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "ready": ready,
                "checks": checks,
                "replay_reference_time": clock.isoformat() if clock else None,
                "storage_backend": repo.backend_name,
                "llm_mode": llm.mode,
                "embedding_mode": embedding_client.mode,
                "prompt_version": cfg.prompt_version,
                "alarm_focus_mode": cfg.alarm_focus_mode,
                "auth_scheme": "HS256_BEARER_JWT",
            },
        )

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
        client_ip = _client_ip(request, trusted_proxy_networks)
        # operator/IP 分别限流计数；锁定双维度：换 IP 绕不过 operator 锁定，
        # NAT 共享出口下 IP 维度阈值放宽 5 倍，单人失败不锁整片出口
        _record_pair(auth_operator_rate_limiter, f"auth:op:{body.operator_id}", auth_ip_rate_limiter, f"auth:ip:{client_ip}")
        ip_threshold = cfg.auth_lockout_threshold * 5
        # PBKDF2 前锁内预占名额，并发尝试无法在检查后全部穿过（TOCTOU）
        reservation = login_lockout.begin_attempt(
            [
                (f"op:{body.operator_id}", cfg.auth_lockout_threshold, True),
                (f"ip:{client_ip}", ip_threshold, False),
            ]
        )
        try:
            # 在线程池执行 PBKDF2，避免高迭代哈希阻塞 FastAPI 异步事件循环
            token = await asyncio.to_thread(
                auth.authenticate_and_issue_token, body.operator_id, body.passcode
            )
        except AuthenticationError as exc:
            login_lockout.complete_attempt(reservation, success=False)
            # 失败审计不冒充受害者：operator_id 记 unauthenticated，
            # 声称账号仅放 details 并标注未验证，不进受害者本人审计查询
            if unauth_audit_limiter.try_record(f"unauth-audit:{client_ip}"):
                await asyncio.to_thread(
                    _audit_best_effort,
                    audit,
                    logger,
                    event_type="AUTH_FAILED",
                    operator_id="unauthenticated",
                    resource_id="/api/v1/auth/token",
                    request_id=getattr(request.state, "request_id", "unknown"),
                    details={
                        "reason": exc.message,
                        "client_ip": client_ip,
                        "claimed_operator_id": body.operator_id,
                        "identity_verified": False,
                    },
                )
            raise
        except BaseException:
            login_lockout.release_attempt(reservation)
            raise
        login_lockout.complete_attempt(reservation, success=True)
        await asyncio.to_thread(
            _audit_best_effort,
            audit,
            logger,
            event_type="AUTH_SUCCESS",
            operator_id=body.operator_id,
            resource_id="/api/v1/auth/token",
            request_id=getattr(request.state, "request_id", "unknown"),
            details={"client_ip": client_ip, "identity_verified": True},
        )
        return TokenIssueResponse(access_token=token, expires_in=cfg.auth_token_ttl_seconds)

    @app.get(
        "/api/v1/tools/devices/resolve",
        response_model=list[DeviceCandidate],
        tags=["readonly-tools"],
        dependencies=[Depends(api_guard)],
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
    @app.get("/api/v1/tools/devices/{device_id:path}/status", tags=["readonly-tools"], dependencies=[Depends(api_guard)])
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

    @app.get("/api/v1/tools/devices/{device_id:path}/alarms", tags=["readonly-tools"], dependencies=[Depends(api_guard)])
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
        dependencies=[Depends(api_guard)],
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
        client_ip = _client_ip(request, trusted_proxy_networks)
        _record_pair(chat_rate_limiter, f"chat:op:{operator.operator_id}", chat_ip_rate_limiter, f"chat:ip:{client_ip}")
        # 排队超时返回 429；名额按实际线程工作计数，客户端断开不提前释放
        await chat_gate.acquire()
        worker = asyncio.ensure_future(
            _run_in_chat_executor(
                chat_executor,
                agent.invoke_turn,
                session_id=body.session_id,
                user_message=body.message,
                operator=operator,
                device_id_hint=body.device_id_hint,
                fault_code_hint=body.fault_code_hint,
                request_id=request.state.request_id,
            )
        )
        try:
            turn = await asyncio.shield(worker)
        except asyncio.CancelledError:
            # 断开后线程继续运行，名额等线程真正结束才释放
            worker.add_done_callback(lambda _done: chat_gate.release())
            telemetry.inc("chat_failures_total")
            raise
        except Exception:
            chat_gate.release()
            telemetry.inc("chat_failures_total")
            raise
        chat_gate.release()
        telemetry.inc("chat_turns_total")
        telemetry.inc("total_input_tokens", turn.input_tokens_estimate)
        if turn.interrupted:
            telemetry.inc("control_interrupts_total")
        return turn

    @app.post("/api/v1/chat/stream", tags=["agent"])
    async def api_chat_stream(
        request: Request,
        body: ChatRequest,
        operator: OperatorDep,
    ) -> StreamingResponse:
        client_ip = _client_ip(request, trusted_proxy_networks)
        _record_pair(chat_rate_limiter, f"chat:op:{operator.operator_id}", chat_ip_rate_limiter, f"chat:ip:{client_ip}")
        await asyncio.to_thread(_preflight_chat_security, body, operator, request.state.request_id)
        # 响应生命周期在发送头部前取得名额，保留排队失败的 HTTP 状态码。
        stream_start = 0.0

        async def acquire_stream_slot() -> None:
            nonlocal stream_start
            await chat_gate.acquire()
            stream_start = time.perf_counter()

        async def event_generator() -> AsyncGenerator[str, None]:
            first_byte_recorded = False
            terminal_recorded = False
            try:
                async with aclosing(agent.stream_turn_events(
                    session_id=body.session_id,
                    user_message=body.message,
                    operator=operator,
                    device_id_hint=body.device_id_hint,
                    fault_code_hint=body.fault_code_hint,
                    request_id=request.state.request_id,
                    executor=chat_executor,
                )) as events:
                    async for event_name, payload in events:
                        if not first_byte_recorded:
                            telemetry.record_sse_first_byte(
                                (time.perf_counter() - stream_start) * 1000.0
                            )
                            first_byte_recorded = True
                        if event_name == "interrupt_required":
                            telemetry.inc("control_interrupts_total")
                        if event_name == "done":
                            terminal_recorded = True
                            if payload.get("failed"):
                                telemetry.inc("chat_failures_total")
                            else:
                                telemetry.inc("chat_turns_total")
                                telemetry.inc(
                                    "total_input_tokens",
                                    int(payload.get("input_tokens_estimate", 0)),
                                )
                        yield _format_sse(event_name, payload)
            finally:
                # 内层生成器收尾后，响应再释放其名额。
                if not terminal_recorded:
                    telemetry.inc("chat_failures_total")
                telemetry.record_sse_complete((time.perf_counter() - stream_start) * 1000.0)

        return OwnedStreamingResponse(
            event_generator(),
            acquire=acquire_stream_slot,
            release=chat_gate.release,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/v1/chat/resume", response_model=ChatTurnResponse, tags=["agent"], dependencies=[Depends(api_guard)])
    async def api_chat_resume(
        request: Request,
        body: ResumeInterruptRequest,
        operator: OperatorDep,
    ) -> ChatTurnResponse:
        validate_operator_context(operator)
        client_ip = _client_ip(request, trusted_proxy_networks)
        _record_pair(chat_rate_limiter, f"chat:op:{operator.operator_id}", chat_ip_rate_limiter, f"chat:ip:{client_ip}")
        await chat_gate.acquire()
        worker = asyncio.ensure_future(_run_in_chat_executor(
            chat_executor,
            agent.resume_interrupted_session,
            session_id=body.session_id,
            operator=operator,
            ticket_no=body.ticket_no,
            note=body.note,
        ))
        try:
            result = await asyncio.shield(worker)
        except asyncio.CancelledError:
            worker.add_done_callback(lambda _d: chat_gate.release())
            telemetry.inc("chat_failures_total")
            raise
        except BaseException:
            chat_gate.release()
            telemetry.inc("chat_failures_total")
            raise
        chat_gate.release()
        telemetry.inc("chat_turns_total")
        telemetry.inc("total_input_tokens", result.input_tokens_estimate)
        return result


    # 人工跟踪簿独立于 Agent、MCP 与源系统，没有设备控制或工单下发接口。
    @app.post("/api/v1/incidents", status_code=201, tags=["incidents"], dependencies=[Depends(api_guard)])
    def register_incident(
        request: Request, body: OpenIncident, operator: OperatorDep
    ) -> dict[str, Any]:
        return incidents.open(body, operator)

    @app.get("/api/v1/incidents", tags=["incidents"], dependencies=[Depends(api_guard)])
    def pending_incidents(
        request: Request,
        response: Response,
        operator: OperatorDep,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0, le=1000000),
    ) -> list[dict[str, Any]]:
        page, total, has_more = incidents.pending_page(operator, limit=limit, offset=offset)
        response.headers["X-Total-Count"] = str(total)
        response.headers["X-Has-More"] = "true" if has_more else "false"
        return page

    @app.get("/api/v1/incidents/{alarm_id}", tags=["incidents"], dependencies=[Depends(api_guard)])
    def get_incident(
        request: Request, alarm_id: str, operator: OperatorDep
    ) -> dict[str, Any]:
        return incidents.get(alarm_id, operator)

    @app.post("/api/v1/incidents/{alarm_id}/actions", tags=["incidents"], dependencies=[Depends(api_guard)])
    def update_incident(
        request: Request,
        alarm_id: str,
        body: IncidentAction,
        operator: OperatorDep,
    ) -> dict[str, Any]:
        return incidents.act(alarm_id, body, operator)

    @app.get("/api/v1/audit/events", tags=["audit"], dependencies=[Depends(api_guard)])
    def api_audit_events(
        request: Request,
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
