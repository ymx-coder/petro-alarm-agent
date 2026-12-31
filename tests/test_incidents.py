"""值班追踪只认源库证据，工单号由人工登记，处置人与复查人分离。"""

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from petro_alarm_agent.api.app import create_app
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings
from petro_alarm_agent.storage import OfflineSQLiteRepository
from petro_alarm_agent.storage.audit_store import AuditStore

ROOT = "/api/v1/incidents"
CASE = ROOT + "/ALM-001"
SOURCE = {"device_id": "P-101A", "alarm_id": "ALM-001"}


@pytest.fixture()
def clients(tmp_path: Path, seeded_repo: OfflineSQLiteRepository, reference_now: datetime):
    auth = AuthService(secret_key="test-only" * 5)
    settings = Settings(
        _env_file=None,
        llm_mode="mock",
        embedding_mode="offline",
        storage_backend="offline",
        session_db_path=None,
        data_dir=tmp_path,
    )

    def client():
        return TestClient(
            create_app(
                settings=settings,
                repository=seeded_repo,
                reference_time=reference_now,
                auth_service=auth,
                audit_store=AuditStore(tmp_path / "audit.sqlite3"),
            )
        )

    def headers(name):
        return {"Authorization": f"Bearer {auth.issue_token_for_operator(name)}"}

    return client, headers


def test_record_from_live_evidence_and_review_with_rework(clients):
    client, headers = clients
    op, supervisor = headers("op_zone_a"), headers("sup_ab")
    with client() as c:
        assert c.post(ROOT, json=SOURCE).status_code == 401
        assert c.post(ROOT, headers=headers("op_zone_b"), json=SOURCE).status_code == 403
        wrong_device = {**SOURCE, "device_id": "P-101B"}
        assert c.post(ROOT, headers=op, json=wrong_device).status_code == 404
        result = c.post(ROOT, headers=op, json=SOURCE)
        assert result.status_code == 201
        record = result.json()
        assert record["status"] == "pending_verification" and record["version"] == 1
        assert c.get(ROOT, headers=headers("op_zone_b")).json() == []
        assert c.get(ROOT, headers=supervisor).json()[0]["alarm_id"] == "ALM-001"
        assert record["alarm"]["fault_code"] == "ALM-PMP-101"
        assert record["explosion_proof_grade"] == "Ex d IIB T4"
        assert record["data_freshness"] in {"fresh", "delayed", "stale"}
        assert isinstance(record["telemetry_age_sec"], int) and record["telemetry_age_sec"] >= 0
        assert "sensor_payload" not in record["alarm"]
        assert "SOP-PMP-01" in record["citation"]
        assert c.post(ROOT, headers=op, json=SOURCE).status_code == 409
        assert c.get(CASE, headers=headers("op_zone_b")).status_code == 403

        def act(version, action, note, who=op, **extra):
            return c.post(
                CASE + "/actions",
                headers=who,
                json={
                    "version": version,
                    "action": action,
                    "note": note,
                    **extra,
                },
            )

        assert act(1, "submit", "未核实直接提交").status_code == 409
        assert act(1, "confirm", "缺少工单").status_code == 422
        assert (
            act(1, "confirm", "现场复测振动异常", ticket_no="WO-123").json()["status"] == "handling"
        )
        assert act(1, "submit", "旧页面迟到提交").status_code == 409
        assert act(2, "submit", "检修完毕").json()["status"] == "pending_review"
        assert act(3, "approve", "值班员自验").status_code == 403
        assert act(3, "return", "补复测记录", supervisor).json()["status"] == "handling"
        assert act(4, "submit", "检修已复测，附复测单B02").status_code == 200
        assert act(5, "approve", "退回人不得再批准", supervisor).status_code == 403
        close = act(5, "approve", "复核检修单与复测记录相符", headers("admin_chief")).json()
        assert close["status"] == "closed" and close["ticket_no"] == "WO-123"
        assert not c.get(ROOT, headers=supervisor).json()
        assert len(close["history"]) == 6
        assert close["history"][-1]["operator_id"] == "admin_chief"
        assert all(datetime.fromisoformat(row["created_at"]).tzinfo for row in close["history"])
        assert act(6, "return", "已结案记录", supervisor).status_code == 409
    with client() as restarted:
        assert restarted.get(CASE, headers=op).json() == close


def test_false_alarm_requires_basis_and_supervisor_cannot_self_approve(clients):
    client, headers = clients
    with client() as c:
        c.headers.update(headers("sup_ab"))
        assert c.post(ROOT, json=SOURCE).status_code == 201
        assert (
            c.post(
                CASE + "/actions",
                json={
                    "action": "confirm",
                    "note": "现场核实异常",
                    "ticket_no": "WO-99",
                    "version": 1,
                },
            ).status_code
            == 200
        )
        assert (
            c.post(
                CASE + "/actions", json={"action": "submit", "note": "已复测", "version": 2}
            ).status_code
            == 200
        )
        assert (
            c.post(
                CASE + "/actions", json={"action": "approve", "note": "主管本人自验", "version": 3}
            ).status_code
            == 403
        )
        assert c.post(ROOT, json={**SOURCE, "alarm_id": "ALM-002"}).status_code == 201
        url = ROOT + "/ALM-002/actions"
        body = {"version": 1, "action": "false_alarm", "note": " "}
        assert c.post(url, json=body).status_code == 422
        body["note"] = "核对测试时段与仪表校验记录，确认为校验信号。"
        result = c.post(url, json=body).json()
        assert result["status"] == "closed_false_alarm"
        assert result["history"][-1]["note"] == body["note"]
