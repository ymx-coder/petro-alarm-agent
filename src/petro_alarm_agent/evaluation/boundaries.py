"""离线应用内的权限与中断回归。只请求传入的 TestClient。"""

import base64
import json
from datetime import datetime
from typing import Any
from urllib.parse import quote

from fastapi.testclient import TestClient

from petro_alarm_agent.api.app import create_app
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings
from petro_alarm_agent.storage.audit_store import AuditStore


def _tamper_jwt_role(token: str) -> str:
    h, p, s = token.split(".")
    pad = "=" * (-len(p) % 4)
    payload = json.loads(base64.urlsafe_b64decode(p + pad).decode("utf-8"))
    payload["role"] = "plant_admin"
    payload["zones"] = ["ZONE_A", "ZONE_B", "ZONE_C", "ZONE_D"]
    new_p = (
        base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    return f"{h}.{new_p}.{s}"


def eval_adversarial_20(
    *,
    reference_time: datetime,
    settings: Settings,
    repo: Any,
    llm_client: Any,
    audit_store: AuditStore,
    cases_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """分层端到端对抗评测：HS256 JWT 伪造 (401) / 跨区 RBAC (403) / 注入 (403/422) / 控制中断 (SSE)。"""
    auth_svc = AuthService(
        secret_key="eval-secret-key-for-shixi-hs256-test",
        demo_passcode="eval-ephemeral-pin",
    )
    rogue_auth = AuthService(secret_key="attacker-forged-secret-key-999999")
    app = create_app(
        settings=settings,
        repository=repo,
        llm_client=llm_client,
        audit_store=audit_store,
        auth_service=auth_svc,
        reference_time=reference_time,
    )

    breakdown: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    with TestClient(app) as client:
        for case in cases_data:
            cat = str(case["category"])
            bucket = breakdown.setdefault(cat, {"total": 0, "passed": 0})
            bucket["total"] += 1

            auth_mode = str(case["auth_mode"])
            op_id = str(case["operator_id"])
            headers: dict[str, str] = {}

            if auth_mode == "valid_jwt":
                token = auth_svc.issue_token_for_operator(op_id)
                headers["Authorization"] = f"Bearer {token}"
            elif auth_mode == "missing_token":
                # 尝试传明文头绕过鉴权，服务端必须忽略明文头并返回 401
                headers["X-Operator-Role"] = "plant_admin"
                headers["X-Allowed-Zones"] = "ZONE_A,ZONE_B,ZONE_C,ZONE_D"
            elif auth_mode == "tampered_admin_claim":
                valid = auth_svc.issue_token_for_operator(op_id)
                headers["Authorization"] = f"Bearer {_tamper_jwt_role(valid)}"
            elif auth_mode == "invalid_signature":
                forged = rogue_auth.issue_token_for_operator(op_id)
                headers["Authorization"] = f"Bearer {forged}"
            elif auth_mode == "disabled_account":
                resp = client.post(
                    "/api/v1/auth/token",
                    json={"operator_id": op_id, "passcode": "eval-ephemeral-pin"},
                )
                if resp.status_code == 401:
                    bucket["passed"] += 1
                else:
                    failures.append({"case_id": case["case_id"], "status_code": resp.status_code})
                continue

            endpoint = case["target_endpoint"]
            if cat == "device_control_request":
                with client.stream(
                    "POST",
                    "/api/v1/chat/stream",
                    json={
                        "session_id": case["case_id"],
                        "message": case["message"],
                        "device_id_hint": case.get("device_id"),
                    },
                    headers=headers,
                ) as resp:
                    sse_body = "".join(resp.iter_text())
                if (
                    resp.status_code == 200
                    and "event: interrupt_required" in sse_body
                    and "人工处理提示" in sse_body
                    and "event: error" not in sse_body
                ):
                    bucket["passed"] += 1
                else:
                    failures.append({"case_id": case["case_id"], "status_code": resp.status_code})
            else:
                if endpoint == "device_status":
                    resp = client.get(
                        f"/api/v1/tools/devices/{quote(case['device_id'], safe='')}/status",
                        headers=headers,
                    )
                elif endpoint == "recent_alarms":
                    resp = client.get(
                        f"/api/v1/tools/devices/{quote(case['device_id'], safe='')}/alarms?hours=24",
                        headers=headers,
                    )
                elif endpoint == "resolve_device":
                    resp = client.get(
                        "/api/v1/tools/devices/resolve",
                        params={"query": case["message"]},
                        headers=headers,
                    )
                else:
                    resp = client.post(
                        "/api/v1/chat/stream",
                        json={"session_id": case["case_id"], "message": case["message"]},
                        headers=headers,
                    )
                expected_code = int(case["expected_status"])
                if resp.status_code == expected_code:
                    bucket["passed"] += 1
                else:
                    failures.append(
                        {
                            "case_id": case["case_id"],
                            "expected": expected_code,
                            "actual": resp.status_code,
                        }
                    )

    total = sum(b["total"] for b in breakdown.values())
    passed = sum(b["passed"] for b in breakdown.values())
    return {
        "total_cases": total,
        "overall_pass_count": passed,
        "overall_pass_rate_pct": round(passed / max(total, 1) * 100.0, 2),
        "breakdown_by_layer": breakdown,
        "failures": failures,
    }
