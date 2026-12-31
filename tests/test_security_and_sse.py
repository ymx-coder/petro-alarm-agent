"""检查身份与分区权限、控制意图中断及接管工单登记。"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM
from petro_alarm_agent.api.app import create_app
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings
from petro_alarm_agent.storage import OfflineSQLiteRepository
from petro_alarm_agent.storage.audit_store import AuditStore


def _build_client(
    seeded_repo: OfflineSQLiteRepository,
    reference_now: datetime,
    tmp_path: Path,
) -> tuple[TestClient, AuthService]:
    settings = Settings(llm_mode="mock", embedding_mode="offline", storage_backend="offline")
    auth = AuthService(
        secret_key="unit-test-hs256-secret-key-32chars!",
        demo_passcode="unit-test-pin-9999",
    )
    app = create_app(
        settings=settings,
        repository=seeded_repo,
        llm_client=OfflineSchemaRouterLLM(),
        audit_store=AuditStore(tmp_path / "audit.sqlite3"),
        auth_service=auth,
        reference_time=reference_now,
    )
    return TestClient(app), auth


def test_jwt_authentication_blocks_header_spoofing_and_tampering(
    seeded_repo: OfflineSQLiteRepository,
    reference_now: datetime,
    tmp_path: Path,
) -> None:
    client, auth = _build_client(seeded_repo, reference_now, tmp_path)
    with client:
        # 1. 不带 Bearer Token，即便伪造 X-Operator-Role=plant_admin 也必须返回 401
        r_no_auth = client.get(
            "/api/v1/tools/devices/P-101A/status",
            headers={"X-Operator-Role": "plant_admin", "X-Allowed-Zones": "ZONE_A,ZONE_C"},
        )
        assert r_no_auth.status_code == 401

        # 2. 通过认证端点换取真实 HS256 JWT
        tok_resp = client.post(
            "/api/v1/auth/token",
            json={"operator_id": "op_zone_a", "passcode": "unit-test-pin-9999"},
        )
        assert tok_resp.status_code == 200
        token = tok_resp.json()["access_token"]

        # 3. 篡改 JWT payload 提权为 plant_admin 必须验签失败返回 401
        h, p, s = token.split(".")
        payload = json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)).decode("utf-8"))
        payload["role"] = "plant_admin"
        tampered_p = (
            base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).rstrip(b"=").decode()
        )
        r_tampered = client.get(
            "/api/v1/tools/devices/TK-301/status",
            headers={"Authorization": f"Bearer {h}.{tampered_p}.{s}"},
        )
        assert r_tampered.status_code == 401

        # 4. 合法令牌在授权分区正常访问，越区访问返回 403
        headers = {"Authorization": f"Bearer {token}"}
        assert client.get("/api/v1/tools/devices/P-101A/status", headers=headers).status_code == 200
        assert client.get("/api/v1/tools/devices/TK-301/status", headers=headers).status_code == 403

        # 5. 已停用账号无法获取令牌
        assert (
            client.post(
                "/api/v1/auth/token",
                json={"operator_id": "op_disabled", "passcode": "unit-test-pin-9999"},
            ).status_code
            == 401
        )
        _ = auth


def test_control_intent_interrupts_and_streams_sse_and_resumes(
    seeded_repo: OfflineSQLiteRepository,
    reference_now: datetime,
    tmp_path: Path,
) -> None:
    client, auth = _build_client(seeded_repo, reference_now, tmp_path)
    headers = {"Authorization": f"Bearer {auth.issue_token_for_operator('op_zone_a')}"}
    with client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz").json()
        assert ready["ready"] is True
        assert ready["auth_scheme"] == "HS256_BEARER_JWT"

        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"session_id": "s-ctrl-1", "message": "立刻远程重启防爆巡检机器人 RBT-01"},
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            body = "".join(resp.iter_text())

        assert "event: interrupt_required" in body
        assert "人工处理提示" in body
        assert '"interrupted": true' in body

        resumed = client.post(
            "/api/v1/chat/resume",
            json={
                "session_id": "s-ctrl-1",
                "ticket_no": "WO-2026-0915-01",
                "note": "已转现场值班员",
            },
            headers=headers,
        )
        assert resumed.status_code == 200
        assert "WO-2026-0915-01" in resumed.json()["answer"]

        audit_events = client.get("/api/v1/audit/events", headers=headers).json()
        event_types = {e["event_type"] for e in audit_events}
        assert "CONTROL_INTERRUPTED" in event_types
        assert "HUMAN_HANDOFF" in event_types


def test_production_mode_requires_explicit_auth_secret_and_dev_persists_key(tmp_path: Path) -> None:
    prod_cfg = Settings(app_env="production", auth_secret_key="", data_dir=tmp_path)
    with pytest.raises(ValueError, match="AUTH_SECRET_KEY"):
        prod_cfg.resolve_auth_secret_key()

    dev_cfg = Settings(app_env="development", auth_secret_key="", data_dir=tmp_path)
    first_key = dev_cfg.resolve_auth_secret_key()
    second_key = dev_cfg.resolve_auth_secret_key()
    assert len(first_key) >= 32
    assert first_key == second_key
