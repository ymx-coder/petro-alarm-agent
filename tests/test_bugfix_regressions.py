"""16 个真实 Bug 的先红后绿（Red -> Green）回归测试套件。"""

from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
import numpy as np
import psycopg
import pytest
from starlette.datastructures import Headers

from petro_alarm_agent.adapters.embeddings import (
    OfflineLSAEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
)
from petro_alarm_agent.adapters.llm import OpenAICompatibleLLMClient
from petro_alarm_agent.agent.graph import AlarmTroubleshootingAgent
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.api import app as api_module
from petro_alarm_agent.api.app import (
    _client_ip,
    _LoginLockoutTracker,
    create_app,
)
from petro_alarm_agent.api.streaming import OwnedStreamingResponse
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings, _atomic_write_dev_key, user_data_dir
from petro_alarm_agent.exceptions import (
    AuthenticationError,
    RateLimitExceededError,
    StorageError,
)
from petro_alarm_agent.incidents import (
    IncidentAction,
    IncidentConflict,
    IncidentLog,
    OpenIncident,
)
from petro_alarm_agent.mcp_server import PetroReadonlyMCPServer, process_stdio_stream
from petro_alarm_agent.schemas import (
    ChatTurnResponse,
    OperatorContext,
    SOPDocument,
    _ensure_aware_utc,
)
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.storage.offline_store import OfflineSQLiteRepository, _normalize_utc
from petro_alarm_agent.storage.postgres_store import PostgresRepository
from petro_alarm_agent.tools.readonly_tools import ReadonlyToolService, _ensure_utc

SECRET = "bugfix-regression-secret-key-0123456789-abcdef"
OP_A = OperatorContext(operator_id="op_zone_a", role="duty_operator", allowed_zones=["ZONE_A"])
OP_B = OperatorContext(operator_id="op_zone_b", role="duty_operator", allowed_zones=["ZONE_B"])
REF_TIME = datetime(2026, 9, 15, 10, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# BUG-01 [P0] SSE 客户端断连击穿 chat_max_concurrency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bug01_sse_disconnect_does_not_breach_concurrency_limit(
    seeded_repo: OfflineSQLiteRepository, tmp_path: Path
) -> None:
    cfg = Settings(
        _env_file=None,
        data_dir=tmp_path,
        offline_db_path=seeded_repo.db_path,
        llm_mode="mock",
        embedding_mode="offline",
        auth_secret_key=SECRET,
        demo_operator_passcode="demo-pass-1",
        admin_demo_passcode="admin-pass-9",
        chat_max_concurrency=1,
        chat_queue_timeout_seconds=0.15,
        chat_rate_limit_per_minute=100,
        replay_reference_time=REF_TIME,
    )
    app = create_app(
        settings=cfg,
        repository=seeded_repo,
        audit_store=AuditStore(tmp_path / "audit.db"),
    )
    token = app.state.auth_service.issue_token_for_operator("op_zone_a")

    worker_entered = threading.Event()
    release_worker = threading.Event()
    worker_exited = threading.Event()

    def slow_invoke(**kwargs: Any) -> ChatTurnResponse:
        worker_entered.set()
        release_worker.wait(5.0)
        worker_exited.set()
        return ChatTurnResponse(session_id=kwargs["session_id"], answer="done")

    app.state.agent.invoke_turn = slow_invoke  # type: ignore[method-assign]

    body_bytes = json.dumps(
        {"session_id": "sse-bug01", "message": "查 P-101A 状态"}
    ).encode("utf-8")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/v1/chat/stream",
        "raw_path": b"/api/v1/chat/stream",
        "query_string": b"",
        "headers": [
            (b"authorization", f"Bearer {token}".encode()),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body_bytes)).encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8080),
    }

    sent_first = asyncio.Event()
    allow_disconnect = asyncio.Event()
    body_delivered = False

    async def receive() -> dict[str, Any]:
        nonlocal body_delivered
        if not body_delivered:
            body_delivered = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await allow_disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        if msg["type"] == "http.response.body" and msg.get("body"):
            sent_first.set()

    async def call_second_chat() -> int:
        second_body = json.dumps(
            {"session_id": "sse-bug01-2", "message": "查 P-101A 状态"}
        ).encode("utf-8")
        second_scope = {
            **scope,
            "path": "/api/v1/chat",
            "raw_path": b"/api/v1/chat",
            "headers": [
                (b"authorization", f"Bearer {token}".encode()),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(second_body)).encode()),
            ],
        }
        delivered = False
        status_code = 0

        async def recv2() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": second_body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send2(msg: dict[str, Any]) -> None:
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = msg["status"]

        await app(second_scope, recv2, send2)
        return status_code

    async with app.router.lifespan_context(app):
        sse_task = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(sent_first.wait(), timeout=3.0)
            # 等待后台线程真正启动
            for _ in range(100):
                if worker_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert worker_entered.is_set()

            # 客户端立刻断开连接，但后台线程仍在运行
            allow_disconnect.set()
            await asyncio.sleep(0.05)

            # 断连后后台线程尚未退出，并发名额不得提前释放！
            assert not worker_exited.is_set()
            assert app.state.chat_gate.active == 1, "断连后后台线程未退出前提前释放了并发名额"
            second_status = await call_second_chat()
            assert second_status == 429, f"预期并发满返回 429，实际 {second_status}"
        finally:
            release_worker.set()
            await asyncio.wait_for(sse_task, timeout=3.0)

    assert worker_exited.is_set()
    assert app.state.chat_gate.active == 0


@pytest.mark.asyncio
async def test_bug01_owned_streaming_response_shield_and_acquire_failure() -> None:
    # 1) acquire 失败时安全关闭未启动的异步生成器
    closed_unstarted = False

    async def gen_fail():
        yield "never"

    g = gen_fail()
    orig_aclose = g.aclose

    async def spy_aclose():
        nonlocal closed_unstarted
        closed_unstarted = True
        await orig_aclose()

    # 包装类代理 aclose
    class _TrackedGen:
        def __aiter__(self):
            return g

        async def aclose(self):
            await spy_aclose()

    async def bad_acquire():
        raise RuntimeError("acquire failed")

    released = False

    def release():
        nonlocal released
        released = True

    resp = OwnedStreamingResponse(_TrackedGen(), acquire=bad_acquire, release=release)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="acquire failed"):
        await resp({"type": "http"}, lambda: asyncio.sleep(0), lambda _m: asyncio.sleep(0))  # type: ignore[arg-type]
    assert closed_unstarted is True
    assert released is False

    # 2) 外层 anyio.CancelScope 被取消时，finally 仍必须等 aclose() 完成后再 release()
    events: list[str] = []
    cleanup_gate = asyncio.Event()
    started = asyncio.Event()

    async def slow_cleanup_gen():
        try:
            started.set()
            yield "chunk1"
            await asyncio.Event().wait()
        finally:
            await cleanup_gate.wait()
            events.append("closed")

    async def ok_acquire():
        events.append("acquired")

    def on_release():
        events.append("released")

    resp2 = OwnedStreamingResponse(slow_cleanup_gen(), acquire=ok_acquire, release=on_release)

    async def send(msg: dict[str, Any]) -> None:
        _ = msg

    async def recv() -> dict[str, Any]:
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def run_under_cancel_scope() -> None:
        with anyio.CancelScope() as scope:

            async def cancel_soon():
                await started.wait()
                await asyncio.sleep(0.02)
                scope.cancel()
                await asyncio.sleep(0.05)
                assert "released" not in events, "cleanup 未结束时绝不能提前 release"
                cleanup_gate.set()

            canceller = asyncio.create_task(cancel_soon())
            try:
                await resp2({"type": "http", "asgi": {"spec_version": "2.3"}}, recv, send)
            finally:
                await canceller

    await asyncio.wait_for(run_under_cancel_scope(), timeout=3.0)
    assert events == ["acquired", "closed", "released"]


# ---------------------------------------------------------------------------
# BUG-02 [P0] _LoginLockoutTracker 全局 DoS
# ---------------------------------------------------------------------------


def test_bug02_login_lockout_tracker_no_global_dos_from_locked_ip_or_successes() -> None:
    now = [1000.0]
    tracker = _LoginLockoutTracker(
        threshold=2, lockout_seconds=60, failure_ttl_seconds=900, max_keys=4, clock=lambda: now[0]
    )

    # 1) 锁定攻击者 IP 后，换随机 operator_id 重放不得把空壳键写满 _states
    for _ in range(2):
        res = tracker.begin_attempt([("op:target", 5, True), ("ip:9.9.9.9", 2, False)])
        tracker.complete_attempt(res, success=False)
    before_keys = len(tracker)
    for i in range(20):
        with pytest.raises(RateLimitExceededError):
            tracker.begin_attempt([(f"op:random-{i}", 5, True), ("ip:9.9.9.9", 2, False)])
    assert len(tracker) == before_keys, "被已锁定维度拒绝的尝试不应提前写入新空壳键"

    # 2) 大量正常用户登录成功后不得占满 max_keys
    for i in range(20):
        res = tracker.begin_attempt([(f"op:good-{i}", 5, True), (f"ip:1.1.1.{i}", 10, False)])
        tracker.complete_attempt(res, success=True)
    # 正常用户成功后空壳应被清理，剩余仅原本有失败/锁定的键
    assert len(tracker) <= 2

    # 3) 即使手工残留空壳条目，_state_for 达上限时也应优先回收空壳
    tracker2 = _LoginLockoutTracker(
        threshold=2, lockout_seconds=60, failure_ttl_seconds=900, max_keys=2, clock=lambda: now[0]
    )
    res_ok = tracker2.begin_attempt([("op:u1", 2, True), ("ip:2.2.2.1", 10, False)])
    tracker2.complete_attempt(res_ok, success=True)
    # 新用户应可顺利通过，不被误锁
    res_ok2 = tracker2.begin_attempt([("op:u2", 2, True), ("ip:2.2.2.2", 10, False)])
    tracker2.complete_attempt(res_ok2, success=True)
    assert len(tracker2) == 0


# ---------------------------------------------------------------------------
# BUG-03 [P0] agent/graph.py 滚动摘要压缩 UnboundLocalError 与引用污染
# ---------------------------------------------------------------------------


def test_bug03_rolling_summary_orphan_message_no_unbound_and_no_citation_leak(
    seeded_repo: OfflineSQLiteRepository, tmp_path: Path
) -> None:
    cfg = Settings(
        _env_file=None,
        data_dir=tmp_path,
        offline_db_path=seeded_repo.db_path,
        max_recent_messages=1,
        llm_mode="mock",
        embedding_mode="offline",
    )
    tools = ReadonlyToolService(seeded_repo, reference_time=REF_TIME)
    from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM

    agent = AlarmTroubleshootingAgent(settings=cfg, tool_service=tools, llm_client=OfflineSchemaRouterLLM())

    # 场景 A：首条即孤立 user 消息溢出，旧代码抛 UnboundLocalError
    state_a: dict[str, Any] = {
        "session_id": "s-orphan-a",
        "request_id": "req-1",
        "operator": OP_A.model_dump(),
        "user_message": "当前消息",
        "selected_tool": "ask_clarification",
        "tool_payload": {},
        "active_device_id": "P-101A",
        "active_fault_code": None,
        "fault_code_source": None,
        "rolling_summary": "",
        "summary_entries": [],
        "recent_messages": [
            {"role": "user", "content": "孤立旧提问"},
        ],
        "citations": [],
        "turn_count": 1,
    }
    out_a = agent._node_synthesize_and_compact(state_a)  # type: ignore[arg-type]
    assert len(out_a["summary_entries"]) == 1
    assert out_a["summary_entries"][0].get("citations", []) == []

    # 场景 B：先弹出带引用的 user+assistant，再弹出孤立 user，引用不得跨轮污染
    state_b: dict[str, Any] = {
        **state_a,
        "recent_messages": [
            {"role": "user", "content": "第一问"},
            {
                "role": "assistant",
                "content": "第一答",
                "tool": "search_sop",
                "citations": ["SOP-PMP-01 §1"],
            },
            {"role": "user", "content": "孤立第二问"},
        ],
    }
    out_b = agent._node_synthesize_and_compact(state_b)  # type: ignore[arg-type]
    assert len(out_b["summary_entries"]) == 2
    assert out_b["summary_entries"][0].get("citations", []) == ["SOP-PMP-01 §1"]
    assert out_b["summary_entries"][1].get("citations", []) == [], "旧轮 citations 不得污染后续孤立 user 条目"


# ---------------------------------------------------------------------------
# BUG-04 [P1] _client_ip 多重 XFF 头与畸形项穿透
# ---------------------------------------------------------------------------


def test_bug04_client_ip_multi_xff_and_malformed_boundary() -> None:
    import ipaddress

    trusted = (ipaddress.ip_network("10.0.0.0/8"),)

    # 1) 多重同名 X-Forwarded-For 头必须合并，取最右非可信 IP，不能只看首个攻击者伪造头
    multi_headers = Headers(
        raw=[
            (b"x-forwarded-for", b"9.9.9.9"),
            (b"x-forwarded-for", b"5.6.7.8"),
        ]
    )
    req_multi = SimpleNamespace(client=SimpleNamespace(host="10.0.0.1"), headers=multi_headers)
    assert _client_ip(req_multi, trusted) == "5.6.7.8"  # type: ignore[arg-type]

    # 2) 从右向左剥离可信代理遇畸形项/unknown 立即停止，绝不跳过采信左侧伪造地址
    for bad_xff in ("1.2.3.4, unknown, 10.0.0.2", "1.2.3.4, garbage", "1.2.3.4, , 10.0.0.2"):
        req_bad = SimpleNamespace(
            client=SimpleNamespace(host="10.0.0.1"),
            headers=Headers(raw=[(b"x-forwarded-for", bad_xff.encode())]),
        )
        resolved = _client_ip(req_bad, trusted)  # type: ignore[arg-type]
        assert resolved != "1.2.3.4", f"XFF={bad_xff!r} 穿透采信了左侧伪造 IP"
        assert resolved == "10.0.0.1"

    # 3) 畸形项在真实非可信 IP 左侧时仍正常返回真实 IP
    req_left_garbage = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.1"),
        headers=Headers(raw=[(b"x-forwarded-for", b"garbage, 5.6.7.8, 10.0.0.2")]),
    )
    assert _client_ip(req_left_garbage, trusted) == "5.6.7.8"  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# BUG-05 [P1] 离线 LSA 全 OOV 查询引发 HTTP 503 STORAGE_ERROR
# ---------------------------------------------------------------------------


def test_bug05_offline_lsa_oov_query_fallback_and_hybrid_hit(
    seeded_repo: OfflineSQLiteRepository,
) -> None:
    client = OfflineLSAEmbeddingClient(dimension=64)
    client.fit_corpus(["离心泵轴承振动过高排查步骤", "电机定子温度异常处置", "机械密封泄漏检查", "压缩机防喘振控制"])
    vecs = client.embed_texts(["zzzzxxxxqqqq", "ALM-PMP-101"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.all(norms > 0.99), f"OOV 文本应回退单位向量而非零向量，实际 norms={norms}"

    # 真实离线仓库混合检索全 OOV + 故障码不得抛 503 StorageError，且准确命中目标规程
    hits = seeded_repo.search_sops(
        "zzzzxxxxqqqq", fault_code="ALM-PMP-101", device_type="pump", mode="hybrid", top_k=5
    )
    assert hits and hits[0].doc_id == "SOP-PMP-01"
    assert hits[0].exact_code_match is True


# ---------------------------------------------------------------------------
# BUG-06 [P1] offline_store.get_recent_alarms ISO 字典序漏检非 UTC / Z 后缀
# ---------------------------------------------------------------------------


def test_bug06_non_utc_and_z_suffix_alarms_not_missed(
    seeded_repo: OfflineSQLiteRepository,
) -> None:
    tz_plus8 = timezone(timedelta(hours=8))
    tz_minus5 = timezone(timedelta(hours=-5))
    dt_plus8 = datetime(2026, 9, 15, 17, 30, tzinfo=tz_plus8)  # 09:30 UTC
    assert _ensure_aware_utc(dt_plus8).tzinfo == UTC and _ensure_aware_utc(dt_plus8).hour == 9
    assert _ensure_utc(dt_plus8).tzinfo == UTC and _ensure_utc(dt_plus8).hour == 9
    assert _normalize_utc(dt_plus8).tzinfo == UTC and _normalize_utc(dt_plus8).hour == 9

    # 直接写入 Z 后缀（恰好等于 ref）与非 UTC 时区偏移（+08:00、-05:00）告警
    with sqlite3.connect(seeded_repo.db_path) as conn:
        conn.execute(
            """
            INSERT INTO alarms (alarm_id, device_id, zone, fault_code, severity, title, description, sensor_payload, triggered_at)
            VALUES (?, 'P-101A', 'ZONE_A', 'ALM-PMP-101', 'HIGH', 'Z后缀边界', 'desc', '{}', ?)
            """,
            ("ALM-BUG06-Z", "2026-09-15T10:00:00Z"),
        )
        conn.execute(
            """
            INSERT INTO alarms (alarm_id, device_id, zone, fault_code, severity, title, description, sensor_payload, triggered_at)
            VALUES (?, 'P-101A', 'ZONE_A', 'ALM-PMP-101', 'HIGH', '东八区偏移', 'desc', '{}', ?)
            """,
            ("ALM-BUG06-P8", datetime(2026, 9, 15, 17, 30, tzinfo=tz_plus8).isoformat()),
        )
        conn.execute(
            """
            INSERT INTO alarms (alarm_id, device_id, zone, fault_code, severity, title, description, sensor_payload, triggered_at)
            VALUES (?, 'P-101A', 'ZONE_A', 'ALM-PMP-101', 'HIGH', '西五区边界内', 'desc', '{}', ?)
            """,
            ("ALM-BUG06-M5", datetime(2026, 9, 14, 5, 5, tzinfo=tz_minus5).isoformat()),
        )
        conn.execute(
            """
            INSERT INTO alarms (alarm_id, device_id, zone, fault_code, severity, title, description, sensor_payload, triggered_at)
            VALUES (?, 'P-101A', 'ZONE_A', 'ALM-PMP-101', 'HIGH', '窗外未来', 'desc', '{}', ?)
            """,
            ("ALM-BUG06-OUT", datetime(2026, 9, 15, 18, 5, tzinfo=tz_plus8).isoformat()),
        )

    alarms = seeded_repo.get_recent_alarms("P-101A", hours=24, reference_time=REF_TIME)
    ids = {a.alarm_id for a in alarms}
    assert "ALM-BUG06-Z" in ids, "Z 后缀告警在 ref 边界被 ISO 字典序漏检"
    assert "ALM-BUG06-P8" in ids, "+08:00 偏移告警被 ISO 字典序漏检"
    assert "ALM-BUG06-M5" in ids, "-05:00 偏移告警被 ISO 字典序漏检"
    assert "ALM-BUG06-OUT" not in ids, "窗口外告警不应被误检"


# ---------------------------------------------------------------------------
# BUG-07 [P1] 覆盖默认线程池饿死 /readyz 与 /auth/token
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bug07_saturated_chat_executor_does_not_starve_readyz_and_auth(
    seeded_repo: OfflineSQLiteRepository, tmp_path: Path
) -> None:
    cfg = Settings(
        _env_file=None,
        data_dir=tmp_path,
        offline_db_path=seeded_repo.db_path,
        llm_mode="mock",
        embedding_mode="offline",
        auth_secret_key=SECRET,
        demo_operator_passcode="demo-pass-1",
        admin_demo_passcode="admin-pass-9",
        chat_max_concurrency=4,
        chat_queue_timeout_seconds=1.0,
        chat_rate_limit_per_minute=100,
        auth_rate_limit_max_attempts=100,
        replay_reference_time=REF_TIME,
    )
    app = create_app(
        settings=cfg,
        repository=seeded_repo,
        audit_store=AuditStore(tmp_path / "audit.db"),
    )
    token = app.state.auth_service.issue_token_for_operator("op_zone_a")

    all_entered = threading.Barrier(4, timeout=3.0)
    release = threading.Event()

    def slow_invoke(**kwargs: Any) -> ChatTurnResponse:
        all_entered.wait()
        release.wait(5.0)
        return ChatTurnResponse(session_id=kwargs["session_id"], answer="ok")

    app.state.agent.invoke_turn = slow_invoke  # type: ignore[method-assign]

    async with app.router.lifespan_context(app):
        loop = asyncio.get_running_loop()
        chat_exec = getattr(app.state, "chat_executor", None)
        assert getattr(loop, "_default_executor", None) is not chat_exec or chat_exec is None
        # 绝不能把 chat-worker 设成事件循环默认线程池
        default_exec = getattr(loop, "_default_executor", None)
        assert not (
            isinstance(default_exec, ThreadPoolExecutor)
            and getattr(default_exec, "_thread_name_prefix", "") == "chat-worker"
        ), "lifespan 不应覆盖事件循环默认线程池"

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            chat_tasks = [
                asyncio.create_task(
                    client.post(
                        "/api/v1/chat",
                        headers={"Authorization": f"Bearer {token}"},
                        json={"session_id": f"sat-{i}", "message": "查 P-101A 状态"},
                    )
                )
                for i in range(4)
            ]
            # 等全部 4 个 chat 请求进入阻塞线程
            await asyncio.sleep(0.15)
            try:
                t0 = time.monotonic()
                ready_resp = await asyncio.wait_for(client.get("/readyz"), timeout=1.5)
                auth_resp = await asyncio.wait_for(
                    client.post(
                        "/api/v1/auth/token",
                        json={"operator_id": "op_zone_a", "passcode": "demo-pass-1"},
                    ),
                    timeout=1.5,
                )
                elapsed = time.monotonic() - t0
                assert ready_resp.status_code == 200
                assert auth_resp.status_code == 200
                assert elapsed < 1.5
            finally:
                release.set()
                responses = await asyncio.wait_for(asyncio.gather(*chat_tasks), timeout=5.0)
                assert all(r.status_code == 200 for r in responses)


# ---------------------------------------------------------------------------
# BUG-09 [P1] 确定性模板回复不污染 /readyz + decide_tool 降级更新健康状态
# ---------------------------------------------------------------------------


def test_bug09_deterministic_template_keeps_readyz_ok_and_decide_tool_degrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:18080/v1", api_key="", model="qwen3-test"
    )
    cfg = Settings(
        _env_file=None,
        app_env="development",
        llm_mode="openai",
        llm_base_url="http://127.0.0.1:18080/v1",
        embedding_mode="offline",
        storage_backend="offline",
        data_dir=tmp_path,
    )
    repo = SimpleNamespace(backend_name="offline_sqlite")
    audit = SimpleNamespace(db_path=tmp_path / "audit.sqlite")
    embedding = SimpleNamespace(mode="offline_lsa")
    for name in ("_probe_storage", "_probe_audit", "_probe_writable"):
        monkeypatch.setattr(api_module, name, lambda *_a: {"status": "ok", "critical": True})

    def readyz_llm_status() -> str:
        return api_module._collect_ready_checks(
            lifecycle_ready=True,
            cfg=cfg,
            repo=repo,  # type: ignore[arg-type]
            audit=audit,  # type: ignore[arg-type]
            llm=client,
            embedding_client=embedding,
        )["llm"]["status"]

    assert readyz_llm_status() == "ok"

    # 正常确定性模板回复（resolve_device / ask_clarification / search_sop 无 hits）不得把 /readyz 标成 degraded
    for tool_name, payload in (
        ("resolve_device", {"candidates": []}),
        ("ask_clarification", {}),
        ("search_sop", {"hits": []}),
    ):
        client.synthesize_answer(
            prompt_bundle={},
            user_message="进料泵",
            active_device_id=None,
            active_fault_code=None,
            rolling_summary="",
            tool_name=tool_name,
            tool_payload=payload,
        )
        assert client.last_synthesis_mode == "offline_deterministic_template"
        assert readyz_llm_status() == "ok", f"{tool_name} 确定性模板不应污染 /readyz"

    # decide_tool 远程故障降级时必须反映到 /readyz
    def failing_chat(**_kw: Any) -> dict[str, Any]:
        raise RuntimeError("upstream down")

    monkeypatch.setattr(client, "_chat_completion", failing_chat)
    decision = client.decide_tool(
        prompt_bundle={"system_prompt": "sys", "tools": []},
        user_message="查 P-101A 状态",
        active_device_id="P-101A",
        active_fault_code=None,
        rolling_summary="",
        recent_messages=[],
    )
    assert decision.model_mode == "offline_schema_router_fallback"
    assert readyz_llm_status() == "degraded", "decide_tool 远程故障降级必须同步更新就绪健康状态"


# ---------------------------------------------------------------------------
# BUG-10 [P1] 下线设备待办隐身 + act/open 幂等参数篡改 + 并发 409
# ---------------------------------------------------------------------------


def test_bug10_decommissioned_device_pending_and_idempotency_validation_and_race(
    seeded_repo: OfflineSQLiteRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = ReadonlyToolService(seeded_repo, reference_time=REF_TIME)
    log = IncidentLog(tmp_path / "inc.db", tools)
    alarms = tools.get_recent_alarms(device_id="P-101A", operator=OP_A, hours=24)
    alarm_id = alarms[0]["alarm_id"]

    rec = log.open(
        OpenIncident(device_id="P-101A", alarm_id=alarm_id, idempotency_key="open-key-0001"),
        OP_A,
    )

    # 1) act() 相同 idempotency_key 但篡改 note / ticket_no / version 必须 409
    act_ok = IncidentAction(
        version=1,
        action="confirm",
        note="现场复核确认轴承振动超标",
        ticket_no="WO-BUG10-1",
        idempotency_key="act-key-0001",
    )
    confirmed = log.act(alarm_id, act_ok, OP_A)
    assert confirmed["version"] == 2
    # 同参重试幂等成功
    assert log.act(alarm_id, act_ok, OP_A)["version"] == 2
    # 篡改 note
    with pytest.raises(IncidentConflict):
        log.act(
            alarm_id,
            IncidentAction(
                version=1,
                action="confirm",
                note="被篡改的说明",
                ticket_no="WO-BUG10-1",
                idempotency_key="act-key-0001",
            ),
            OP_A,
        )
    # 篡改 ticket_no
    with pytest.raises(IncidentConflict):
        log.act(
            alarm_id,
            IncidentAction(
                version=1,
                action="confirm",
                note="现场复核确认轴承振动超标",
                ticket_no="WO-BUG10-2",
                idempotency_key="act-key-0001",
            ),
            OP_A,
        )
    # 传入错误 version
    with pytest.raises(IncidentConflict):
        log.act(
            alarm_id,
            IncidentAction(
                version=2,
                action="confirm",
                note="现场复核确认轴承振动超标",
                ticket_no="WO-BUG10-1",
                idempotency_key="act-key-0001",
            ),
            OP_A,
        )

    # 2) 并发竞态模拟：open() 与 act() 在 _append 遭遇 IntegrityError 时回查最新记录
    orig_append = log._append

    def race_append_open(record, operator, **kwargs):
        # 模拟另一并发请求已先写入同键同参记录，然后本请求撞 IntegrityError
        orig_append(record, operator, **kwargs)
        raise IncidentConflict("并发冲突") from sqlite3.IntegrityError("UNIQUE constraint failed")

    alarm_id_2 = alarms[1]["alarm_id"]
    monkeypatch.setattr(log, "_append", race_append_open)
    raced_open = log.open(
        OpenIncident(device_id="P-101A", alarm_id=alarm_id_2, idempotency_key="open-race-0001"),
        OP_A,
    )
    assert raced_open["alarm_id"] == alarm_id_2
    # act() 并发同键同参也应幂等返回
    raced_act = log.act(
        alarm_id_2,
        IncidentAction(
            version=1,
            action="false_alarm",
            note="传感器接线松动确认误报",
            idempotency_key="act-race-0001",
        ),
        OP_A,
    )
    assert raced_act["status"] == "closed_false_alarm"
    monkeypatch.setattr(log, "_append", orig_append)

    # 3) 设备下线（从 devices 表删除）后，同分区操作员仍能在 pending_page() 看到该待办（与 get() 一致）
    with sqlite3.connect(seeded_repo.db_path) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("DELETE FROM devices WHERE device_id = 'P-101A'")
        conn.commit()

    got = log.get(rec["alarm_id"], OP_A)
    assert got["alarm_id"] == rec["alarm_id"]
    page, total, _ = log.pending_page(OP_A)
    assert any(item["alarm_id"] == rec["alarm_id"] for item in page), "下线设备待办不应从交接队列隐身"
    assert total >= 1
    # 跨分区操作员仍不可见
    page_b, total_b, _ = log.pending_page(OP_B)
    assert not any(item["alarm_id"] == rec["alarm_id"] for item in page_b)
    assert total_b == 0


# ---------------------------------------------------------------------------
# BUG-12 [P1] PostgresRepository 事务外算 Embedding + psycopg.Error -> 503 + deadline
# ---------------------------------------------------------------------------


def test_bug12_postgres_releases_conn_before_embed_and_wraps_psycopg_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_connections = 0
    conns_during_embed: list[int] = []

    class _TrackingEmbedding(OfflineLSAEmbeddingClient):
        def embed_query(self, text: str) -> np.ndarray:
            conns_during_embed.append(open_connections)
            return super().embed_query(text)

    emb = _TrackingEmbedding(dimension=4)
    sop = SOPDocument(
        doc_id="SOP-PG-1",
        title="离心泵振动处置",
        section="第1节",
        device_type="pump",
        fault_codes=["ALM-PMP-101"],
        keywords=[],
        content="核对轴承振动读数。",
        citation="SOP-PG-1 §1",
    )
    vec = emb.embed_texts(["离心泵振动处置 第1节 核对轴承振动读数。"])[0].tolist()
    sop_row = {**sop.model_dump(), "embedding": json.dumps(vec)}

    repo = PostgresRepository("postgresql://unused/db", emb)

    class _Cur:
        def __init__(self) -> None:
            self.last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return None

        def execute(self, sql: str, _params: Any = None) -> None:
            self.last_sql = sql

        def fetchall(self) -> list[dict[str, Any]]:
            if "WITH candidates AS" in self.last_sql:
                return [{**sop.model_dump(), "vec_score": 0.99, "exact_match": True, "total_score": 2.99}]
            return [sop_row]

    class _Conn:
        def __enter__(self):
            nonlocal open_connections
            open_connections += 1
            return self

        def __exit__(self, *_a: Any):
            nonlocal open_connections
            open_connections -= 1
            return None

        def cursor(self):
            return _Cur()

        def rollback(self):
            return None

    monkeypatch.setattr(repo, "_connect", lambda **_kw: _Conn())
    hits = repo.search_sops("振动异常", fault_code="ALM-PMP-101", device_type="pump")
    assert len(hits) == 1
    assert conns_during_embed == [0], f"Embedding 计算期间不应占用 DB 连接，实际打开连接数={conns_during_embed}"

    # 2) 所有查询方法遇到裸 psycopg.Error 统一转为 StorageError (503)
    class _FailingCur:
        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return None

        def execute(self, *_a: Any) -> None:
            raise psycopg.OperationalError("connection reset by peer")

    class _FailingConn:
        def __enter__(self):
            return self

        def __exit__(self, *_a: Any):
            return None

        def cursor(self):
            return _FailingCur()

    monkeypatch.setattr(repo, "_connect", lambda **_kw: _FailingConn())
    for call in (
        lambda: repo.is_empty(),
        lambda: repo.resolve_devices("泵", allowed_zones=["ZONE_A"]),
        lambda: repo.get_device("P-101A"),
        lambda: repo.get_recent_alarms("P-101A"),
        lambda: repo.search_sops("振动"),
        lambda: repo.matches_data_manifest(devices=[], alarms=[], sops=[]),
    ):
        with pytest.raises(StorageError) as exc_info:
            call()
        assert exc_info.value.status_code == 503


def test_bug12_embedding_post_limited_enforces_total_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TrickleStream(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(20):
                time.sleep(0.05)
                yield b" "

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_TrickleStream())

    orig_client = httpx.Client

    def fake_client(**kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)
    emb = OpenAICompatibleEmbeddingClient(
        base_url="http://127.0.0.1:8000/v1",
        api_key="k",
        model="bge",
        dimension=4,
        timeout_seconds=0.12,
        strict=True,
        max_retries=0,
    )
    t0 = time.monotonic()
    with pytest.raises(StorageError):
        emb.embed_texts(["规程"])
    assert time.monotonic() - t0 < 0.6, "慢速分块流应在总 deadline 内被中止"


# ---------------------------------------------------------------------------
# BUG-13 [P1] auth.py Verify-Then-Parse + mcp_server 泄漏与深嵌套 JSON
# ---------------------------------------------------------------------------


def test_bug13_auth_verifies_signature_before_json_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import petro_alarm_agent.auth as auth_mod

    auth = AuthService(secret_key=SECRET, demo_passcode="demo-pass-1")
    loads_calls = 0
    real_loads = auth_mod.json.loads

    def spy_loads(*args: Any, **kwargs: Any) -> Any:
        nonlocal loads_calls
        loads_calls += 1
        return real_loads(*args, **kwargs)

    monkeypatch.setattr(auth_mod.json, "loads", spy_loads)

    h = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    nested = ("[" * 2500) + ("]" * 2500)
    p = base64.urlsafe_b64encode(nested.encode()).rstrip(b"=").decode()
    bad_sig = base64.urlsafe_b64encode(b"\x00" * 32).rstrip(b"=").decode()

    with pytest.raises(AuthenticationError):
        auth.verify_bearer_token(f"Bearer {h}.{p}.{bad_sig}")
    assert loads_calls == 0, "验签失败前绝不能调用 json.loads"


def test_bug13_mcp_stdio_deep_json_and_executor_shutdown(
    seeded_repo: OfflineSQLiteRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = ReadonlyToolService(seeded_repo, reference_time=REF_TIME)
    server = PetroReadonlyMCPServer(tools, OP_A)

    # 1) 深嵌套 JSON 触发 RecursionError 时不崩溃，返回 JSON-RPC -32700
    import petro_alarm_agent.mcp_server as mcp_mod

    def raise_recursion(_s: str) -> Any:
        raise RecursionError("maximum recursion depth exceeded")

    with monkeypatch.context() as scoped:
        scoped.setattr(mcp_mod.json, "loads", raise_recursion)
        out = io.StringIO()
        process_stdio_stream(server, io.StringIO('{"jsonrpc":"2.0"}\n'), out)
    resp = json.loads(out.getvalue().strip())
    assert resp["error"]["code"] == -32700

    # 2) 早退路径（stdout 写失败）也必须关闭 ThreadPoolExecutor

    shutdown_called = False
    real_pool = mcp_mod.ThreadPoolExecutor

    class _TrackedPool(real_pool):  # type: ignore[misc]
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            nonlocal shutdown_called
            shutdown_called = True
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(mcp_mod, "ThreadPoolExecutor", _TrackedPool)

    class _BrokenOut:
        def write(self, _s: str) -> int:
            raise BrokenPipeError("broken")

        def flush(self) -> None:
            pass

    process_stdio_stream(server, io.StringIO("{bad json\n"), _BrokenOut())  # type: ignore[arg-type]
    assert shutdown_called is True, "早退路径必须关闭 ThreadPoolExecutor"


# ---------------------------------------------------------------------------
# BUG-14 [P2] SSE 中断流 completed + interrupted_before_restart + 墓碑锁/有序淘汰 + sessions 延迟加载
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bug14_sse_interrupt_done_break_not_audited_as_cancelled() -> None:
    audit_events: list[str] = []

    def invoke(**kwargs: Any) -> ChatTurnResponse:
        return ChatTurnResponse(
            session_id=kwargs["session_id"],
            answer="人工接管",
            selected_tool="block_control_intent",
            interrupted=True,
            interrupt_reason="控制意图",
            manual_action_guidance="请人工操作",
            model_mode="control_guard",
        )

    stub = SimpleNamespace(
        invoke_turn=invoke,
        _llm=SimpleNamespace(mode="offline"),
        _audit=SimpleNamespace(record=lambda **kw: audit_events.append(kw["event_type"])),
    )
    cleanup = asyncio.Event()
    gen = AlarmTroubleshootingAgent.stream_turn_events(
        stub,  # type: ignore[arg-type]
        session_id="s-int",
        user_message="停泵",
        operator=OP_A,
        cleanup_done=cleanup,
    )
    try:
        async for ev, _payload in gen:
            if ev == "done":
                break
    finally:
        await gen.aclose()
    assert cleanup.is_set()
    assert "SSE_STREAM_CANCELLED" not in audit_events, "收到中断 done 后正常退出不应误记取消审计"


def test_bug14_interrupted_before_restart_cleared_and_sessions_lazy_load(
    seeded_repo: OfflineSQLiteRepository, tmp_path: Path
) -> None:
    db_path = tmp_path / "sessions.sqlite3"
    cfg = Settings(
        _env_file=None,
        data_dir=tmp_path,
        offline_db_path=seeded_repo.db_path,
        session_db_path=db_path,
        llm_mode="mock",
        embedding_mode="offline",
    )
    tools = ReadonlyToolService(seeded_repo, reference_time=REF_TIME)
    from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM

    # 1) 重启后 interrupted_before_restart=True，执行一轮正常排查应清除该标志
    agent1 = AlarmTroubleshootingAgent(settings=cfg, tool_service=tools, llm_client=OfflineSchemaRouterLLM())
    t1 = agent1.invoke_turn(session_id="s-rst", user_message="远程停泵 P-101A", operator=OP_A)
    assert t1.interrupted is True

    agent2 = AlarmTroubleshootingAgent(settings=cfg, tool_service=tools, llm_client=OfflineSchemaRouterLLM())
    assert agent2.get_session_snapshot("s-rst", OP_A).interrupted_before_restart is True
    t2 = agent2.invoke_turn(session_id="s-rst", user_message="查 P-101A 状态", operator=OP_A)
    assert t2.interrupted is False
    assert agent2.get_session_snapshot("s-rst", OP_A).interrupted_before_restart is False
    res = agent2.resume_interrupted_session(session_id="s-rst", operator=OP_A, ticket_no="WO-001")
    assert "服务已重启" not in res.answer

    # 2) sessions.py:locked() 内存未命中时应先加载 DB 既有快照
    store_b = SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=db_path)
    store_a = SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=db_path)
    with store_a.locked(OP_A, "cross-worker") as snap_a:
        snap_a.active_device_id = "P-101A"
        snap_a.turn_count = 1
    # store_b 启动早于 cross-worker 创建，首次 locked 不应撞 IntegrityError，且应看到 P-101A
    with store_b.locked(OP_A, "cross-worker") as snap_b:
        assert snap_b.active_device_id == "P-101A"
        assert snap_b.turn_count == 1
        snap_b.turn_count = 2
    assert store_b.inspect("cross-worker", OP_A).turn_count == 2


# ---------------------------------------------------------------------------
# BUG-15 [P2] audit_store 合法截断 JSON + config.py Windows 平台兼容
# ---------------------------------------------------------------------------


def test_bug15_audit_truncation_valid_json_and_config_windows_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AuditStore(tmp_path / "audit.db")
    huge = {"payload": "石化告警内容-" * 20000}
    store.record(event_type="HUGE", operator_id="op_zone_a", details=huge)
    rows = store.list_events(event_type="HUGE", limit=1)
    assert len(rows) == 1
    det = rows[0]["details"]
    assert not det.get("corrupt"), "超长审计详情截断后必须是合法 JSON，不能变成 corrupt"
    assert det.get("truncated") is True
    assert isinstance(det.get("original_length"), int) and det["original_length"] > 65536
    assert isinstance(det.get("preview"), str) and len(det["preview"]) > 0

    # allow_nan=False：不得写入裸 NaN
    store.record(event_type="NAN_EVT", operator_id="op_zone_a", details={"v": float("nan")})
    with sqlite3.connect(tmp_path / "audit.db") as conn:
        raw_nan = conn.execute(
            "SELECT details_json FROM audit_events WHERE event_type = 'NAN_EVT'"
        ).fetchone()[0]
    assert "NaN" not in raw_nan
    json.loads(raw_nan)

    # config.py: 无 os.fchmod 时 _atomic_write_dev_key 正常工作
    import petro_alarm_agent.config as cfg_mod

    monkeypatch.delattr(cfg_mod.os, "fchmod", raising=False)
    key_file = tmp_path / ".dev_jwt_secret"
    secret = _atomic_write_dev_key(key_file, replace=False)
    assert len(secret) == 64 and key_file.is_file()

    # user_data_dir 在任意宿主平台正确判定 POSIX XDG_DATA_HOME
    home = tmp_path / "home"
    assert user_data_dir(
        environ={"XDG_DATA_HOME": "/tmp/xdg-data"}, platform="linux", home=home
    ) == Path("/tmp/xdg-data/petro-alarm-agent")


# ---------------------------------------------------------------------------
# BUG-16 [P2] verify_readme_metrics 核对 README.md + verify.py 支持并列 logit
# ---------------------------------------------------------------------------


def test_bug16_verify_readme_metrics_reads_readme_and_verify_py_allows_tied_logits(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    checks_dir = str(repo_root / "checks")
    tools_dir = str(repo_root / "benchmarks" / "real_v4" / "tools")
    for d in (checks_dir, tools_dir):
        if d not in sys.path:
            sys.path.insert(0, d)

    import verify as v4_verify
    import verify_readme_metrics

    # 1) 篡改 README.md 中核心数字时 verify_readme_metrics 必须检测并报错
    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    tampered_readme = tmp_path / "README.md"
    tampered_readme.write_text(readme_text.replace("143/150", "149/150"), encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)):
        verify_readme_metrics.verify(readme_path=tampered_readme)

    # 2) verify.py 对并列 logit（order 与 rank 顺序在 tie 处不同但单调非递增）不应假失败
    heldout = json.loads((repo_root / "reports" / "real-v4" / "heldout.json").read_text(encoding="utf-8"))
    tied = copy.deepcopy(heldout)
    # 挑一条样本，把第 4、5 名（索引 3、4）设为严格并列，且在 order 中把 rank[4] 放在 rank[3] 之前
    # 注意不改动 top1/top2/choice 逻辑（仅改动尾部两个低分候选，验证决定与统计完全不变）
    target_row = None
    for row in tied["rows"]:
        r = row["v4"]
        rank = r["rank"]
        order = r["order"]
        if order.index(rank[4]) < order.index(rank[3]):
            target_row = row
            break
    assert target_row is not None
    r4 = target_row["v4"]
    order = r4["order"]
    rank = r4["rank"]
    idx3 = order.index(rank[3])
    idx4 = order.index(rank[4])
    # 将第 4 名（索引 3）与第 5 名（索引 4）的 logit 置为同一更低值（确保单调非递增且不改变选择）
    low_val = min(r4["logits"][idx3], r4["logits"][idx4])
    r4["logits"][idx3] = low_val
    r4["logits"][idx4] = low_val
    # 在不破坏统计的前提下，仅当该改写未改变 policy.decide 结果时才验通过
    v4_verify.verify(tied)
