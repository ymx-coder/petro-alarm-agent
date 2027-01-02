"""fix100 A 组（1-25）回归测试：鉴权限流/锁定、控制意图、配置、日志、MCP、schema、异常。"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import io
import json
import logging
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError as PydanticValidationError

from petro_alarm_agent.api.app import (
    _AsyncConcurrencyGate,
    _client_ip,
    _LoginLockoutTracker,
    _SlidingWindowRateLimiter,
    create_app,
)
from petro_alarm_agent.auth import AuthService, default_operator_registry
from petro_alarm_agent.config import Settings, parse_trusted_proxies
from petro_alarm_agent.exceptions import (
    AuthenticationError,
    PetroAgentError,
    RateLimitExceededError,
    ValidationError,
)
from petro_alarm_agent.logging_utils import mask_sensitive_text, setup_logging
from petro_alarm_agent.mcp_server import PetroReadonlyMCPServer, process_stdio_stream
from petro_alarm_agent.schemas import (
    ChatRequest,
    ChatTurnResponse,
    OperatorContext,
    SOPSearchRequest,
)
from petro_alarm_agent.security import detect_control_intent, sanitize_text_input
from petro_alarm_agent.storage.audit_store import AuditStore

STRONG_SECRET = "fix100-a-test-secret-key-0123456789abcdef"
OP_PASS = "op-a-pass-1234"
OP_B_PASS = "op-b-pass-1234"


def _make_app(seeded_repo: Any, tmp_path: Path, audit: Any = None, **cfg_overrides: Any):
    cfg_kwargs: dict[str, Any] = {
        "_env_file": None,
        "app_env": "development",
        "auth_secret_key": STRONG_SECRET,
        "llm_mode": "mock",
        "embedding_mode": "offline",
        "storage_backend": "offline",
        "data_dir": tmp_path,
    }
    cfg_kwargs.update(cfg_overrides)
    cfg = Settings(**cfg_kwargs)
    auth = AuthService(
        secret_key=STRONG_SECRET,
        operator_passcodes={"op_zone_a": OP_PASS, "op_zone_b": OP_B_PASS},
    )
    audit_store = audit or AuditStore(tmp_path / "audit.sqlite3")
    app = create_app(settings=cfg, repository=seeded_repo, audit_store=audit_store, auth_service=auth)
    return app, auth, audit_store


def _login(client: TestClient, operator_id: str, passcode: str, **headers: str):
    return client.post(
        "/api/v1/auth/token",
        json={"operator_id": operator_id, "passcode": passcode},
        headers=headers or None,
    )


# ---------------------------------------------------------------------------
# 1/3/5/6/7 登录：双维度锁定与限流、可信代理、TOCTOU、审计、422 脱敏
# ---------------------------------------------------------------------------


def test_client_ip_trusted_proxy_only() -> None:
    def fake_request(peer: str, xff: str | None):
        headers = {"x-forwarded-for": xff} if xff else {}
        return SimpleNamespace(client=SimpleNamespace(host=peer), headers=headers)

    # 默认不采信 XFF
    assert _client_ip(fake_request("10.0.0.1", "1.2.3.4"), ()) == "10.0.0.1"
    trusted = parse_trusted_proxies("10.0.0.0/8")
    # 直连对端不可信时不采信
    assert _client_ip(fake_request("9.9.9.9", "1.2.3.4"), trusted) == "9.9.9.9"
    # 可信代理后解析真实客户端；链中可信跳逐级剥离
    assert _client_ip(fake_request("10.0.0.1", "1.2.3.4"), trusted) == "1.2.3.4"
    assert _client_ip(fake_request("10.0.0.1", "1.2.3.4, 10.0.0.2"), trusted) == "1.2.3.4"
    assert _client_ip(fake_request("10.0.0.1", "1.2.3.4, 5.6.7.8"), trusted) == "5.6.7.8"
    # 畸形 XFF 整体忽略
    assert _client_ip(fake_request("10.0.0.1", "not-an-ip"), trusted) == "10.0.0.1"


def test_login_dual_dimension_lockout_and_nat(seeded_repo: Any, tmp_path: Path) -> None:
    app, _auth, _audit = _make_app(
        seeded_repo,
        tmp_path,
        trusted_proxies="10.0.0.1",
        auth_lockout_threshold=3,
        auth_lockout_seconds=60,
        auth_rate_limit_max_attempts=100,
    )
    with TestClient(app, client=("10.0.0.1", 5000)) as client:
        # 同一 operator 从 IP1 失败 3 次锁定，换 IP2 用正确口令仍被 operator 维度锁定
        for _ in range(3):
            assert _login(client, "op_zone_a", "wrong-pass", **{"X-Forwarded-For": "1.1.1.1"}).status_code == 401
        locked = _login(client, "op_zone_a", OP_PASS, **{"X-Forwarded-For": "2.2.2.2"})
        assert locked.status_code == 429
        # NAT 共享出口：op_zone_b 不受 op_zone_a 锁定牵连
        assert _login(client, "op_zone_b", OP_B_PASS, **{"X-Forwarded-For": "1.1.1.1"}).status_code == 200


def test_login_rate_limit_operator_ip_separate(seeded_repo: Any, tmp_path: Path) -> None:
    app, _auth, _audit = _make_app(
        seeded_repo,
        tmp_path,
        auth_lockout_threshold=0,
        auth_rate_limit_max_attempts=2,
        auth_rate_limit_window_seconds=60,
    )
    with TestClient(app) as client:
        assert _login(client, "op_zone_a", "wrong-pass").status_code == 401
        assert _login(client, "op_zone_a", "wrong-pass").status_code == 401
        # operator 维度已达上限
        assert _login(client, "op_zone_a", OP_PASS).status_code == 429
        # 另一 operator 同 IP 不受牵连（IP 维度阈值独立且更宽）
        assert _login(client, "op_zone_b", OP_B_PASS).status_code == 200


def test_login_lockout_toctou_concurrent_reservation() -> None:
    tracker = _LoginLockoutTracker(threshold=5, lockout_seconds=60)
    admitted: list[Any] = []
    rejected: list[Any] = []

    def attempt() -> None:
        try:
            admitted.append(
                tracker.begin_attempt([("op:op_zone_a", 5, True), ("ip:1.1.1.1", 25, False)])
            )
        except RateLimitExceededError:
            rejected.append(1)

    threads = [threading.Thread(target=attempt) for _ in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # 预占后只有阈值内的尝试能进入 PBKDF2，其余在检查点即被拒
    assert len(admitted) == 5
    assert len(rejected) == 25


@pytest.mark.asyncio
async def test_login_concurrent_http_attempts_capped(seeded_repo: Any, tmp_path: Path) -> None:
    app, _auth, _audit = _make_app(
        seeded_repo,
        tmp_path,
        auth_lockout_threshold=3,
        auth_lockout_seconds=60,
        auth_rate_limit_max_attempts=1000,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        responses = await asyncio.gather(
            *[
                client.post(
                    "/api/v1/auth/token",
                    json={"operator_id": "op_zone_a", "passcode": "wrong-pass"},
                )
                for _ in range(12)
            ]
        )
    codes = [r.status_code for r in responses]
    assert codes.count(401) == 3
    assert codes.count(429) == 9


def test_auth_audit_success_failure_isolation_and_sampling(
    seeded_repo: Any, tmp_path: Path
) -> None:
    # 6：成功审计；失败不进受害者查询
    app, _auth, audit = _make_app(seeded_repo, tmp_path, auth_lockout_threshold=0)
    with TestClient(app) as client:
        assert _login(client, "op_zone_a", "wrong-pass").status_code == 401
        assert _login(client, "op_zone_a", OP_PASS).status_code == 200
    victim_events = audit.list_events(operator_id="op_zone_a")
    assert [e["event_type"] for e in victim_events] == ["AUTH_SUCCESS"]
    assert victim_events[0]["details"]["identity_verified"] is True
    unauth_events = audit.list_events(operator_id="unauthenticated", event_type="AUTH_FAILED")
    assert len(unauth_events) == 1
    assert unauth_events[0]["details"]["claimed_operator_id"] == "op_zone_a"
    assert unauth_events[0]["details"]["identity_verified"] is False


def test_bad_token_audit_failure_and_flood(seeded_repo: Any, tmp_path: Path) -> None:
    # 5：审计写失败不把 401 变 500；未认证审计限流采样
    class CountingAudit(AuditStore):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.calls = 0

        def record(self, **kwargs: Any) -> str:  # type: ignore[override]
            self.calls += 1
            raise RuntimeError("audit db down")

    audit = CountingAudit(tmp_path / "audit2.sqlite3")
    app, _auth, _ = _make_app(
        seeded_repo, tmp_path, audit=audit, unauth_audit_rate_limit_per_minute=2
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        for _ in range(6):
            resp = client.get(
                "/api/v1/tools/devices/P-101A/status",
                headers={"Authorization": "Bearer bad.token.value"},
            )
            assert resp.status_code == 401
    assert audit.calls <= 2


def test_validation_422_redacts_passcode(seeded_repo: Any, tmp_path: Path) -> None:
    app, _auth, _audit = _make_app(seeded_repo, tmp_path)
    secret = "s3cr3t-passcode-value-" + "x" * 200
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/auth/token", json={"operator_id": "op_zone_a", "passcode": secret}
        )
        assert resp.status_code == 422
        assert secret not in resp.text
        assert "[REDACTED]" in resp.text
        # 缺字段时 input 是整个请求体，内嵌口令同样脱敏
        resp2 = client.post("/api/v1/auth/token", json={"passcode": "valid-pass-1234"})
        assert resp2.status_code == 422
        assert "valid-pass-1234" not in resp2.text


# ---------------------------------------------------------------------------
# 4 限流/锁定 TTL 与上限
# ---------------------------------------------------------------------------


def test_rate_limiter_ttl_and_key_cap() -> None:
    now = [1000.0]
    limiter = _SlidingWindowRateLimiter(
        max_requests=2, window_seconds=60, max_keys=3, clock=lambda: now[0]
    )
    for i in range(10):
        with contextlib.suppress(Exception):
            limiter.check_and_record(f"key-{i}")  # 活跃桶不淘汰、新键 fail-closed（极限#4）
    assert len(limiter) <= 3
    now[0] += 3600
    limiter.check_and_record("fresh")
    # 过期桶被淘汰
    assert len(limiter) == 1


def test_lockout_failure_ttl_and_key_cap() -> None:
    now = [1000.0]
    tracker = _LoginLockoutTracker(
        threshold=2, lockout_seconds=60, failure_ttl_seconds=100, max_keys=3, clock=lambda: now[0]
    )
    for i in range(10):
        try:
            reservation = tracker.begin_attempt([(f"op:user-{i}", 2, True)])
        except Exception:
            continue  # 锁定/失败状态不淘汰、新键 fail-closed（极限#3）
        tracker.complete_attempt(reservation, success=False)
    assert len(tracker) <= 3
    # 失败计数过期：间隔超过 TTL 的两次失败不触发锁定
    tracker2 = _LoginLockoutTracker(
        threshold=2, lockout_seconds=60, failure_ttl_seconds=100, clock=lambda: now[0]
    )
    r = tracker2.begin_attempt([("op:op_zone_a", 2, True)])
    tracker2.complete_attempt(r, success=False)
    now[0] += 200
    r = tracker2.begin_attempt([("op:op_zone_a", 2, True)])
    tracker2.complete_attempt(r, success=False)
    # 未锁定，仍可尝试
    r = tracker2.begin_attempt([("op:op_zone_a", 2, True)])
    tracker2.complete_attempt(r, success=True)


# ---------------------------------------------------------------------------
# 2/19 控制意图豁免与输入消毒
# ---------------------------------------------------------------------------


def test_control_intent_exemption_tightened() -> None:
    dangerous = [
        "按规程现在停机",
        "关闭阀门说明原因",
        "请关闭阀门的操作规程",
        "规程是什么，现在停机",
        "为什么停机，关闭阀门",
        "关闭阀门说明原因是什么",
        "close the valve and explain why",
    ]
    safe = [
        "调节阀阀位卡涩的排查规程是什么",
        "紧急停车联锁触发后的排查步骤是什么",
        "关闭阀门的原因是什么",
        "停机规程是什么",
        "按规程停机的步骤是什么",
        "查询停机记录",
        "what is the shutdown procedure",
    ]
    for text in dangerous:
        assert detect_control_intent(text).is_control_intent is True, text
    for text in safe:
        assert detect_control_intent(text).is_control_intent is False, text


def test_sanitize_rejects_control_chars() -> None:
    for bad in ["a\r\nb", "a\x1b[31mb", "a\u202eb", "a\x00b", "a\ud800b", "a\x07b"]:
        with pytest.raises(ValidationError):
            sanitize_text_input(bad)
    assert sanitize_text_input("  查 P-101A 状态  ") == "查 P-101A 状态"


# ---------------------------------------------------------------------------
# 8/9 非 chat 限流并发、chat 排队超时与断开名额
# ---------------------------------------------------------------------------


def test_non_chat_endpoints_rate_limited_and_concurrency(
    seeded_repo: Any, tmp_path: Path
) -> None:
    app, auth, _audit = _make_app(seeded_repo, tmp_path, api_rate_limit_per_minute=2)
    headers = {"Authorization": f"Bearer {auth.issue_token_for_operator('op_zone_a')}"}
    with TestClient(app) as client:
        first = client.get("/api/v1/tools/devices/P-101A/status", headers=headers)
        assert first.status_code == 200, first.text
        assert (
            client.post(
                "/api/v1/tools/sops/search", headers=headers, json={"query": "振动异常"}
            ).status_code
            == 200
        )
        # 同 operator 额度耗尽后设备/SOP/incidents/audit/resume 全部 429
        assert client.get("/api/v1/tools/devices/P-101A/status", headers=headers).status_code == 429
        assert client.get("/api/v1/incidents", headers=headers).status_code == 429
        assert client.get("/api/v1/audit/events", headers=headers).status_code == 429
        assert (
            client.post(
                "/api/v1/chat/resume",
                headers=headers,
                json={"session_id": "s-1", "ticket_no": "T-1"},
            ).status_code
            == 429
        )

    app2, auth2, _ = _make_app(seeded_repo, tmp_path, api_max_concurrency=1)
    headers2 = {"Authorization": f"Bearer {auth2.issue_token_for_operator('op_zone_a')}"}
    assert app2.state.api_semaphore.acquire(blocking=False)
    try:
        with TestClient(app2) as client:
            resp = client.get("/api/v1/tools/devices/P-101A/status", headers=headers2)
            assert resp.status_code == 429
    finally:
        app2.state.api_semaphore.release()


@pytest.mark.asyncio
async def test_chat_gate_queue_timeout() -> None:
    gate = _AsyncConcurrencyGate(max_concurrency=1, queue_timeout_seconds=0.05)
    await gate.acquire()
    with pytest.raises(RateLimitExceededError):
        await gate.acquire()
    gate.release()
    await gate.acquire()
    gate.release()
    assert gate.active == 0


@pytest.mark.asyncio
async def test_chat_disconnect_holds_slot_until_thread_done(
    seeded_repo: Any, tmp_path: Path
) -> None:
    app, auth, _audit = _make_app(
        seeded_repo, tmp_path, chat_max_concurrency=1, chat_queue_timeout_seconds=0.2
    )
    started = threading.Event()
    release_thread = threading.Event()

    def blocking_invoke(**kwargs: Any) -> ChatTurnResponse:
        started.set()
        release_thread.wait(timeout=10)
        return ChatTurnResponse(session_id=kwargs["session_id"], answer="ok")

    app.state.agent.invoke_turn = blocking_invoke  # type: ignore[method-assign]
    headers = {"Authorization": f"Bearer {auth.issue_token_for_operator('op_zone_a')}"}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        task = asyncio.create_task(
            client.post(
                "/api/v1/chat",
                headers=headers,
                json={"session_id": "s-1", "message": "查 P-101A 状态"},
            )
        )
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # 线程仍在跑，名额未释放：新请求排队超时 429
        resp = await client.post(
            "/api/v1/chat",
            headers=headers,
            json={"session_id": "s-2", "message": "查 P-101A 状态"},
        )
        assert resp.status_code == 429
        release_thread.set()
        for _ in range(50):
            if app.state.chat_gate.active == 0:
                break
            await asyncio.sleep(0.05)
        assert app.state.chat_gate.active == 0
        resp2 = await client.post(
            "/api/v1/chat",
            headers=headers,
            json={"session_id": "s-3", "message": "查 P-101A 状态"},
        )
        assert resp2.status_code == 200


# ---------------------------------------------------------------------------
# 10/22 JWT 寿命与 base64 规范
# ---------------------------------------------------------------------------


def _craft_token(payload: dict[str, Any], secret: str = STRONG_SECRET) -> str:
    def enc(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    header = enc(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = enc(json.dumps(payload).encode())
    sig = hmac.new(secret.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest()
    return f"{header}.{body}.{enc(sig)}"


def _base_payload(**overrides: Any) -> dict[str, Any]:
    now = int(time.time())
    payload: dict[str, Any] = {
        "sub": "op_zone_a",
        "role": "duty_operator",
        "zones": ["ZONE_A"],
        "iat": now,
        "nbf": now,
        "exp": now + 3600,
    }
    payload.update(overrides)
    return payload


def test_jwt_lifetime_iat_nbf_and_ttl_clamp() -> None:
    auth = AuthService(secret_key=STRONG_SECRET)
    token = auth.issue_token_for_operator("op_zone_a", ttl_seconds=10 * 365 * 86400)
    payload = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))
    assert payload["exp"] - payload["iat"] == 86400
    assert auth.verify_bearer_token(f"Bearer {token}").operator_id == "op_zone_a"

    now = int(time.time())
    bad_payloads = [
        _base_payload(iat=now + 3600, nbf=now, exp=now + 7200),  # 未来 iat
        _base_payload(nbf=now + 3600),  # 未来 nbf
        _base_payload(iat=now - 200000, exp=now + 3600),  # exp-iat 超最长寿命
        {k: v for k, v in _base_payload().items() if k != "iat"},  # 缺 iat
        _base_payload(iat="now"),  # iat 类型非法
    ]
    for payload in bad_payloads:
        with pytest.raises(AuthenticationError):
            auth.verify_bearer_token(f"Bearer {_craft_token(payload)}")


def test_jwt_base64_strict_canonical() -> None:
    auth = AuthService(secret_key=STRONG_SECRET)
    token = auth.issue_token_for_operator("op_zone_a")
    header, body, sig = token.split(".")
    for bad in [
        f"{header}.{body}.{sig}!!",
        f"{header}.{body}.{sig}=",
        f"{header}=.{body}.{sig}",
        f"{header}.{body}+/.{sig}",
    ]:
        with pytest.raises(AuthenticationError):
            auth.verify_bearer_token(f"Bearer {bad}")
    # 非规范尾比特：改最后一个字符但解码字节不变，必须拒绝
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    original = base64.urlsafe_b64decode(sig + "=" * (-len(sig) % 4))
    for ch in alphabet:
        if ch == sig[-1]:
            continue
        candidate = sig[:-1] + ch
        if base64.urlsafe_b64decode(candidate + "=" * (-len(candidate) % 4)) == original:
            with pytest.raises(AuthenticationError):
                auth.verify_bearer_token(f"Bearer {header}.{body}.{candidate}")
            break
    else:  # pragma: no cover
        pytest.skip("no malleable variant found")


# ---------------------------------------------------------------------------
# 11/12/15 配置校验
# ---------------------------------------------------------------------------


def test_config_passcode_length_and_mapping_validation() -> None:
    with pytest.raises(PydanticValidationError):
        Settings(_env_file=None, demo_operator_passcode="abc")
    with pytest.raises(PydanticValidationError):
        Settings(_env_file=None, admin_demo_passcode="x" * 129)
    with pytest.raises(PydanticValidationError):
        Settings(_env_file=None, demo_operator_passcode=" valid-pass ")
    # 未知账号不静默忽略
    with pytest.raises(PydanticValidationError):
        Settings(
            _env_file=None,
            operator_passcodes_json=json.dumps({"no_such_user": "valid-pass-1"}),
        )
    # strip 后键碰撞不静默覆盖
    with pytest.raises(PydanticValidationError):
        Settings(
            _env_file=None,
            operator_passcodes_json=json.dumps(
                {"op_zone_a": "valid-pass-1", " op_zone_a ": "valid-pass-2"}
            ),
        )
    # 口令首尾空格报错而非 strip
    with pytest.raises(PydanticValidationError):
        Settings(
            _env_file=None,
            operator_passcodes_json=json.dumps({"op_zone_a": " valid-pass-1 "}),
        )
    ok = Settings(
        _env_file=None,
        operator_passcodes_json=json.dumps({" op_zone_a ": "valid-pass-1"}),
    )
    assert ok.resolve_operator_passcodes() == {"op_zone_a": "valid-pass-1"}
    with pytest.raises(ValueError):
        default_operator_registry(operator_passcodes={"ghost": "valid-pass-1"})
    with pytest.raises(ValueError):
        default_operator_registry(demo_passcode="abc")


def test_config_qwen3_cross_field_validation() -> None:
    with pytest.raises(PydanticValidationError):
        Settings(_env_file=None, llm_model="   ")
    assert Settings(_env_file=None, llm_model=" Qwen3-14B ").llm_model == "Qwen3-14B"
    with pytest.raises(PydanticValidationError):
        Settings(_env_file=None, llm_mode="openai", llm_base_url="  ")
    assert (
        Settings(_env_file=None, llm_mode="openai", llm_base_url=" http://x/v1 ").llm_base_url
        == "http://x/v1"
    )
    with pytest.raises(PydanticValidationError):
        Settings(_env_file=None, llm_enable_thinking=True, llm_max_tokens=256)
    assert Settings(_env_file=None, llm_enable_thinking=True, llm_max_tokens=1024)


# ---------------------------------------------------------------------------
# 13/14 开发密钥原子创建与文件类型
# ---------------------------------------------------------------------------


def _dev_settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, app_env="development", auth_secret_key="", data_dir=tmp_path)


def test_dev_key_self_heal_empty_and_truncated(tmp_path: Path) -> None:
    key_file = tmp_path / ".dev_jwt_secret"
    key_file.write_text("", encoding="utf-8")
    first = _dev_settings(tmp_path).resolve_auth_secret_key()
    assert len(first) >= 32
    assert _dev_settings(tmp_path).resolve_auth_secret_key() == first
    key_file.write_text("truncated", encoding="utf-8")
    second = _dev_settings(tmp_path).resolve_auth_secret_key()
    assert len(second) >= 32 and second != "truncated"
    assert _dev_settings(tmp_path).resolve_auth_secret_key() == second
    assert oct(key_file.stat().st_mode & 0o777) == "0o600"


def test_dev_key_concurrent_create_consistent(tmp_path: Path) -> None:
    results: list[str] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(_dev_settings(tmp_path).resolve_auth_secret_key())
        )
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(results)) == 1


def test_dev_key_rejects_fifo_symlink_dir(tmp_path: Path) -> None:
    key_file = tmp_path / ".dev_jwt_secret"
    if hasattr(os, "mkfifo"):
        os.mkfifo(key_file)
        with pytest.raises(ValueError):
            _dev_settings(tmp_path).resolve_auth_secret_key()
        key_file.unlink()
    target = tmp_path / "target"
    target.write_text(STRONG_SECRET, encoding="utf-8")
    key_file.symlink_to(target)
    with pytest.raises(ValueError, match="符号链接"):
        _dev_settings(tmp_path).resolve_auth_secret_key()
    key_file.unlink()
    key_file.mkdir()
    with pytest.raises(ValueError):
        _dev_settings(tmp_path).resolve_auth_secret_key()


# ---------------------------------------------------------------------------
# 16/17/18/19 日志脱敏
# ---------------------------------------------------------------------------


def test_mask_sensitive_json_colon_token_and_uri() -> None:
    cases = [
        ('{"password": "hunter2secret", "access_token":"tok-abcdef123"}', ["hunter2secret", "tok-abcdef123"]),
        ("password: hunter2secret, access_token: tok-abcdef123", ["hunter2secret", "tok-abcdef123"]),
        ("Authorization: Token abcdef1234567890", ["abcdef1234567890"]),
        ("'api_key': 'key-abcdef123'", ["key-abcdef123"]),
        (
            "postgresql+psycopg://u:p@ssw0rd@db:5432/x",
            ["p@ssw0rd", "ssw0rd"],
        ),
        ("rediss://u:secretpw@cache:6379/0 amqps://u:p@ss@mq/vh", ["secretpw", "p@ss"]),
    ]
    for raw, secrets in cases:
        masked = mask_sensitive_text(raw)
        for secret in secrets:
            assert secret not in masked, raw
        assert "[REDACTED]" in masked
    assert "postgresql+psycopg://u:[REDACTED]@db:5432/x" in mask_sensitive_text(
        "postgresql+psycopg://u:p@ssw0rd@db:5432/x"
    )
    # 非敏感计数不误伤
    assert mask_sensitive_text("token_count=123") == "token_count=123"
    # CRLF/ANSI/双向符消毒
    masked = mask_sensitive_text("evil\r\nFAKE \x1b[31mred\x1b[0m \u202espoof")
    assert "\r" not in masked and "\n" not in masked and "\x1b" not in masked
    assert "\u202e" not in masked


def test_setup_logging_propagate_and_existing_handlers() -> None:
    logger = logging.getLogger("petro_alarm_agent")
    root = logging.getLogger()
    child = logging.getLogger("petro_alarm_agent.mcp")
    saved = (list(logger.handlers), logger.propagate, list(root.handlers), list(child.handlers))
    stream = io.StringIO()
    root_stream = io.StringIO()
    child_stream = io.StringIO()
    try:
        logger.handlers.clear()
        plain = logging.StreamHandler(stream)
        plain.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(plain)
        root_handler = logging.StreamHandler(root_stream)
        root_handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(root_handler)
        child_handler = logging.StreamHandler(child_stream)
        child_handler.setFormatter(logging.Formatter("%(message)s"))
        child.addHandler(child_handler)

        configured = setup_logging("INFO")
        assert configured.propagate is False
        configured.info("password=hunter2secret")
        assert "hunter2secret" not in stream.getvalue()
        assert "[REDACTED]" in stream.getvalue()
        # root 既有 handler 的 formatter 也已装脱敏
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "api_key=key-abcdef123", (), None)
        assert "key-abcdef123" not in root_handler.format(record)
        assert "key-abcdef123" not in child_handler.format(record)
    finally:
        logger.handlers[:] = saved[0]
        logger.propagate = saved[1]
        root.handlers[:] = saved[2]
        child.handlers[:] = saved[3]


# ---------------------------------------------------------------------------
# 20/21/23 MCP
# ---------------------------------------------------------------------------


class _FakeTools:
    def resolve_device(self, **kwargs: Any) -> list[Any]:
        return []

    def get_device_status(self, **kwargs: Any) -> dict[str, Any]:
        return {"device_id": kwargs["device_id"], "note": "lone \ud800 surrogate"}

    def get_recent_alarms(self, **kwargs: Any) -> list[Any]:
        return []

    def search_sop(self, **kwargs: Any) -> list[Any]:
        return []


def _mcp() -> PetroReadonlyMCPServer:
    op = OperatorContext(operator_id="op_zone_a", role="duty_operator", allowed_zones=["ZONE_A"])
    return PetroReadonlyMCPServer(_FakeTools(), op)  # type: ignore[arg-type]


def test_mcp_handshake_state_machine() -> None:
    mcp = _mcp()
    # initialize 前 tools/call、tools/list 拒绝；ping 允许
    resp = mcp.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "get_device_status", "arguments": {"device_id": "P-101A"}}}
    )
    assert resp is not None and resp["error"]["code"] == -32002
    assert mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {
        "jsonrpc": "2.0", "id": 2, "result": {},
    }
    init = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}})
    assert init is not None and "result" in init
    # 重复 initialize 拒绝
    again = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 4, "method": "initialize", "params": {}})
    assert again is not None and "error" in again
    # initialized 通知不回复；带 id 回复错误
    assert mcp.handle_jsonrpc({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    with_id = mcp.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 5, "method": "notifications/initialized"}
    )
    assert with_id is not None and "error" in with_id
    # 其它通知无 id 不回复、带 id 回复错误
    assert mcp.handle_jsonrpc({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None
    assert mcp.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 6, "method": "notifications/cancelled"}
    )["error"]
    ok = mcp.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
         "params": {"name": "get_device_status", "arguments": {"device_id": "P-101A"}}}
    )
    assert ok is not None and ok["result"]["isError"] is False


def test_mcp_surrogate_output_sanitized() -> None:
    mcp = _mcp()
    mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": "init-\ud800", "method": "initialize", "params": {}})
    resp = mcp.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": "call-\ud800", "method": "tools/call",
         "params": {"name": "get_device_status", "arguments": {"device_id": "P-101A"}}}
    )
    rendered = json.dumps(resp, ensure_ascii=False)
    rendered.encode("utf-8")  # 不得抛 UnicodeEncodeError
    assert "\ud800" not in rendered
    # stdio 全链路含孤代理 id
    stdin = io.StringIO(
        '{"jsonrpc":"2.0","id":"x\\ud800","method":"ping"}\n'
    )
    stdout = io.StringIO()
    process_stdio_stream(_mcp(), stdin, stdout)
    stdout.getvalue().encode("utf-8")
    assert json.loads(stdout.getvalue())["result"] == {}


def test_mcp_stdio_overlong_boundary_and_discard_cap() -> None:
    ping = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
    # 恰好等于上限合法
    stdout = io.StringIO()
    process_stdio_stream(_mcp(), io.StringIO(ping + "\n"), stdout, max_line_chars=len(ping))
    assert json.loads(stdout.getvalue())["result"] == {}
    # 超上限 1 字符报错，下一行恢复
    stdout = io.StringIO()
    process_stdio_stream(
        _mcp(), io.StringIO(ping + " \n" + ping + "\n"), stdout, max_line_chars=len(ping)
    )
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines[0]["error"]["code"] == -32600
    assert lines[1]["result"] == {}
    # 无换行洪泛超过丢弃上限：报错后终止，后续行不再处理
    stdout = io.StringIO()
    process_stdio_stream(
        _mcp(),
        io.StringIO("x" * 500 + "\n" + ping + "\n"),
        stdout,
        max_line_chars=50,
        max_discard_chars=100,
    )
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(lines) == 1 and lines[0]["error"]["code"] == -32600


def test_mcp_stdio_overlong_error_immediate() -> None:
    stdout = io.StringIO()
    state = {"calls": 0}

    class SlowStdin(io.StringIO):
        def readline(self, size: int = -1) -> str:  # type: ignore[override]
            state["calls"] += 1
            if state["calls"] == 2:
                # 丢弃阶段开始前错误必须已写出
                assert "-32600" in stdout.getvalue()
            return super().readline(size)

    process_stdio_stream(
        _mcp(), SlowStdin("x" * 200 + "\n"), stdout, max_line_chars=50
    )
    assert "-32600" in stdout.getvalue()


# ---------------------------------------------------------------------------
# 24/25 schema 与异常 details
# ---------------------------------------------------------------------------


def test_schemas_whitespace_normalization() -> None:
    chat = ChatRequest(
        session_id="  s-1  ",
        message="  查状态  ",
        device_id_hint="  p-101a ",
        fault_code_hint="   ",
    )
    assert chat.session_id == "s-1"
    assert chat.message == "查状态"
    assert chat.device_id_hint == "P-101A"
    assert chat.fault_code_hint is None
    with pytest.raises(PydanticValidationError):
        ChatRequest(session_id="   ", message="查状态")
    with pytest.raises(PydanticValidationError):
        ChatRequest(session_id="s-1", message="   ")
    sop = SOPSearchRequest(query="  振动异常  ", fault_code=" alm-pmp-101 ")
    assert sop.query == "振动异常"
    assert sop.fault_code == "ALM-PMP-101"
    with pytest.raises(PydanticValidationError):
        SOPSearchRequest(query="   ")


def test_exception_details_serializable_and_deep_copied() -> None:
    nested: dict[str, Any] = {"items": [1, 2]}
    details: dict[str, Any] = {
        "when": datetime(2026, 12, 31, tzinfo=UTC),
        "nan": float("nan"),
        "inf": float("inf"),
        "nested": nested,
        "tags": {"b", "a"},
        "raw": b"bytes",
        "pair": (1, "x"),
    }
    details["self"] = details
    exc = PetroAgentError("boom \ud800", details=details)
    nested["items"].append(3)
    details["when"] = "mutated"
    assert exc.details["nested"] == {"items": [1, 2]}
    assert exc.details["when"] == "2026-12-31T00:00:00+00:00"
    assert exc.details["nan"] == "NaN"
    assert exc.details["inf"] == "Infinity"
    assert exc.details["tags"] == ["a", "b"]
    assert exc.details["self"] == "[circular]"
    json.dumps(exc.details, allow_nan=False).encode("utf-8")
    exc.message.encode("utf-8")


@pytest.mark.asyncio
async def test_chat_stream_queue_timeout_429(seeded_repo: Any, tmp_path: Path) -> None:
    app, auth, _audit = _make_app(
        seeded_repo, tmp_path, chat_max_concurrency=1, chat_queue_timeout_seconds=0.1
    )
    headers = {"Authorization": f"Bearer {auth.issue_token_for_operator('op_zone_a')}"}
    await app.state.chat_gate.acquire()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={"session_id": "s-1", "message": "查 P-101A 状态"},
            )
            assert resp.status_code == 429
    finally:
        app.state.chat_gate.release()
