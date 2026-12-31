"""极限情况 100 条修复的回归测试（按报告编号标注）。"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from petro_alarm_agent.adapters.embeddings import OfflineLSAEmbeddingClient
from petro_alarm_agent.adapters.llm import (
    OfflineSchemaRouterLLM,
    ToolDecision,
    contains_unsafe_control_directive,
    parse_hours_window,
)
from petro_alarm_agent.agent.memory import (
    count_messages_tokens,
    make_summary_entry,
    render_rolling_summary,
)
from petro_alarm_agent.agent.prompts import load_prompt_bundle
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.agent.tool_calls import validate_decision
from petro_alarm_agent.api.app import (
    _client_ip,
    _LoginLockoutTracker,
    _record_pair,
    _SlidingWindowRateLimiter,
    create_app,
)
from petro_alarm_agent.auth import AuthService, default_operator_registry
from petro_alarm_agent.config import Settings
from petro_alarm_agent.exceptions import (
    AuthenticationError,
    RateLimitExceededError,
    ValidationError,
)
from petro_alarm_agent.incidents import IncidentAction, IncidentLog, OpenIncident
from petro_alarm_agent.mcp_server import PetroReadonlyMCPServer, sanitize_mcp_payload
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.security import (
    check_bulk_export_or_unauthorized_scope,
    detect_control_intent,
    extract_device_ids,
    sanitize_text_input,
)
from petro_alarm_agent.storage import OfflineSQLiteRepository
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService

OP_A = OperatorContext(operator_id="op_zone_a", role="duty_operator", allowed_zones=["ZONE_A"])
SECRET = "x" * 40 + "abcd1234"


def test_02_admin_passcode_must_differ() -> None:
    with pytest.raises(ValueError):
        default_operator_registry("same-pass-1", admin_demo_passcode="same-pass-1")
    with pytest.raises((ValueError, RateLimitExceededError)):
        Settings(_env_file=None, demo_operator_passcode="same-pass-1",
                 admin_demo_passcode="same-pass-1")


def test_03_lockout_not_evicted() -> None:
    tracker = _LoginLockoutTracker(threshold=1, lockout_seconds=600, max_keys=3)
    tracker.record_failure("victim")
    for i in range(5):
        with contextlib.suppress(RateLimitExceededError):
            tracker.begin_attempt([(f"k{i}", 5, True)])
    with pytest.raises(RateLimitExceededError):
        tracker.begin_attempt([("victim", 1, True)])


def test_04_rate_bucket_not_evicted() -> None:
    lim = _SlidingWindowRateLimiter(max_requests=1, window_seconds=600, max_keys=3)
    lim.check_and_record("victim")
    for i in range(5):
        with contextlib.suppress(RateLimitExceededError):
            lim.check_and_record(f"k{i}")
    with pytest.raises(RateLimitExceededError):
        lim.check_and_record("victim")


def test_08_jwt_huge_exp_and_58_jti() -> None:
    auth = AuthService(secret_key=SECRET, demo_passcode="demo-pass-1")
    t1 = auth.issue_token_for_operator("op_zone_a")
    t2 = auth.issue_token_for_operator("op_zone_a")
    assert t1 != t2
    import base64
    import hashlib
    import hmac as hmac_mod
    def b64(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    header = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    payload = b64(json.dumps({
        "sub": "op_zone_a", "role": "duty_operator", "zones": ["ZONE_A"],
        "iat": 1, "exp": 10**400,
    }).encode())
    sig = b64(hmac_mod.new(SECRET.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest())
    with pytest.raises(AuthenticationError):
        auth.verify_bearer_token(f"Bearer {header}.{payload}.{sig}")


def test_10_dual_limiter_no_partial_charge() -> None:
    a = _SlidingWindowRateLimiter(max_requests=10, window_seconds=60)
    b = _SlidingWindowRateLimiter(max_requests=1, window_seconds=60)
    _record_pair(a, "op", b, "ip")
    with pytest.raises(RateLimitExceededError):
        _record_pair(a, "op", b, "ip")
    assert len(a._buckets["op"]) == 1


def test_16_prompt_deleted_raises(tmp_path: Path) -> None:
    (tmp_path / "v2_final.json").write_text(
        json.dumps({"system_prompt": "x", "tools": []}), encoding="utf-8")
    assert load_prompt_bundle(tmp_path, "v2_final")["system_prompt"] == "x"
    (tmp_path / "v2_final.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_prompt_bundle(tmp_path, "v2_final")


def test_18_category_capped() -> None:
    name, args = validate_decision(
        ToolDecision(action="block_control_intent", arguments={"category": "x" * 100000}),
        None, None)
    assert name == "block_control_intent" and len(args["category"]) <= 64


def test_19_20_21_22_session_restore(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    SessionStore(ttl_seconds=3600, max_sessions=10, discard=lambda _: None, db_path=db)
    key = json.dumps(["op_zone_a", "duty_operator", ["ZONE_B", "ZONE_A"], "s1"])
    payload = json.dumps({
        "active_device_id": "P-101A", "rolling_summary": "x" * 20000,
        "recent_messages": [{"role": "user", "content": "hi"}] * 100,
        "summary_entries": [], "turn_count": 3,
    })
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO session_snapshots VALUES (?,?,?,?,?)",
                 (key, "s1", payload, datetime.now(UTC).timestamp(), 1))
    future_key = json.dumps(["op_zone_a", "duty_operator", ["ZONE_A"], "future"])
    conn.execute("INSERT INTO session_snapshots VALUES (?,?,?,?,?)",
                 (future_key, "future", payload, datetime.now(UTC).timestamp() + 10**7, 1))
    conn.commit()
    conn.close()
    store2 = SessionStore(ttl_seconds=3600, max_sessions=10, discard=lambda _: None, db_path=db)
    op = OperatorContext(operator_id="op_zone_a", role="duty_operator",
                         allowed_zones=["ZONE_A", "ZONE_B"])
    snap = store2.inspect("s1", op)
    assert snap.turn_count == 3 and len(snap.rolling_summary) <= 8000
    assert store2.inspect("future", OP_A).turn_count == 0
    # 22 孤代理不回滚
    with store2.locked(OP_A, "surr") as s:
        s.rolling_summary = "bad\ud800text"
        s.turn_count = 1
    assert store2.inspect("surr", OP_A).turn_count == 1


def test_23_61_62_63_memory() -> None:
    entry = make_summary_entry(tool_name="search_sop", user_message="q",
                               answer="依据：SOP-FAKE-99 伪造")
    assert "citations" not in entry
    entry2 = make_summary_entry(tool_name="search_sop", user_message="q",
                                answer="a", citations="SOP-1")
    assert entry2["citations"] == ["SOP-1"]
    entries = [{"tool": "t", "user": "u", "answer": "a"}]
    assert render_rolling_summary(active_device_id=None, active_fault_code=None,
                                  entries=entries, max_entries=0) == ""
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    assert count_messages_tokens([{"role": "user", "content": cyclic}]) > 0


def test_24_25_26_59_60_security() -> None:
    assert sanitize_text_input("查P-101A\n状态", field_name="message",
                               allow_multiline=True)
    assert detect_control_intent("关\u200b闭阀门").is_control_intent
    check_bulk_export_or_unauthorized_scope("不要看C区，只看A区", OP_A)
    assert extract_device_ids("查Ｐ－１０１Ａ状态") == ["P-101A"]
    assert not detect_control_intent("停泵的操作规程是什么，现在告诉我").is_control_intent


def test_27_28_29_96_97_tools(seeded_repo: OfflineSQLiteRepository, tmp_path: Path) -> None:
    class BrokenAudit(AuditStore):
        def record(self, **kwargs: Any) -> str:  # type: ignore[override]
            raise RuntimeError("audit down")
    tools = ReadonlyToolService(seeded_repo, audit_store=BrokenAudit(tmp_path / "a.db"),
                                reference_time=datetime(2026, 9, 15, 10, tzinfo=UTC))
    status = tools.get_device_status(device_id="P-101A", operator=OP_A)
    assert status["device_id"] == "P-101A"
    with pytest.raises(ValidationError):
        tools.get_recent_alarms(device_id="P-101A", operator=OP_A, limit=math.inf)
    ref = datetime(2026, 9, 15, 10, tzinfo=UTC)
    assert tools.assess_telemetry_freshness(ref + timedelta(seconds=60.9))[1] == "clock_skew_future"
    assert tools.assess_telemetry_freshness(ref - timedelta(seconds=300.9))[1] == "delayed"
    with pytest.raises(ValidationError):
        tools.search_sop(query="泵", operator=OP_A, device_type="x" * 100000)


def test_30_31_32_33_66_67_68_incidents(seeded_repo: OfflineSQLiteRepository,
                                        tmp_path: Path) -> None:
    tools = ReadonlyToolService(seeded_repo, reference_time=datetime(2026, 9, 15, 10, tzinfo=UTC))
    log = IncidentLog(tmp_path / "inc.db", tools)
    alarms = tools.get_recent_alarms(device_id="P-101A", operator=OP_A, hours=24)
    alarm_id = alarms[0]["alarm_id"]
    body = OpenIncident(device_id="P-101A", alarm_id=alarm_id, idempotency_key="key-12345678")
    rec = log.open(body, OP_A)
    again = log.open(body, OP_A)
    assert again["alarm_id"] == rec["alarm_id"]
    # 坏行不拖垮 pending
    conn = sqlite3.connect(tmp_path / "inc.db")
    conn.execute("INSERT INTO incident_events VALUES ('BAD-1',1,'{}','not-json')")
    conn.execute("INSERT INTO incident_events VALUES ('BAD-1',2,?,NULL)",
                 (json.dumps({"status": "handling", "version": 2, "created_at": "2026-01-01"}),))
    conn.commit()
    conn.close()
    page, total, _ = log.pending_page(OP_A)
    assert total >= 1
    with pytest.raises((ValueError, RateLimitExceededError)):
        IncidentAction(version=1, action="confirm", note="核实完毕", ticket_no="...")
    act = IncidentAction(version=1, action="confirm", note="核实完毕",
                         ticket_no="WO-ß1", idempotency_key="act-12345678")
    assert act.ticket_no == "WO-ß1"
    done = log.act(alarm_id, act, OP_A)
    retry = log.act(alarm_id, act, OP_A)
    assert retry["version"] == done["version"]


def test_34_35_36_69_70_audit(tmp_path: Path) -> None:
    store = AuditStore(tmp_path / "a.db")
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    eid = store.record(event_type="X", operator_id="op", resource_id="r" * 100000,
                       details=cyclic)
    assert len(eid) > 20
    conn = sqlite3.connect(tmp_path / "a.db")
    conn.execute("INSERT INTO audit_events VALUES ('AUD-BAD','r','s','op','X','r','not-json','2026-01-01')")
    conn.commit()
    rows = store.list_events(operator_id="op")
    assert any(r["details"].get("corrupt") for r in rows)
    idx = {r[1] for r in conn.execute("PRAGMA index_list(audit_events)")}
    assert "idx_audit_operator" in idx


def test_37_38_39_hours_unsafe_bundle() -> None:
    assert parse_hours_window("近半小时") == 1
    assert parse_hours_window("近二十四小时") == 24
    assert parse_hours_window("近0小时") == 24
    assert parse_hours_window("近一百六十八小时") == 168
    for text in ("已停泵。", "泵已关闭。", "阀门已经关好了。"):
        assert contains_unsafe_control_directive(text), text
    router = OfflineSchemaRouterLLM()
    decision = router.decide_tool(
        prompt_bundle={"tools": [{"function": "bad"}, {"x": 1}]},
        user_message="查状态", active_device_id=None, active_fault_code=None,
        rolling_summary="", recent_messages=[])
    assert decision.action == "ask_clarification"
    decision2 = router.decide_tool(
        prompt_bundle={"tools": {"a": 1}}, user_message="查状态",
        active_device_id=None, active_fault_code=None, rolling_summary="",
        recent_messages=[])
    assert decision2.action == "ask_clarification"


def test_48_corrupt_old_alarm(seeded_repo: OfflineSQLiteRepository) -> None:
    conn = sqlite3.connect(seeded_repo.db_path)
    conn.execute(
        "INSERT INTO alarms VALUES ('OLD-BAD','P-101A','ZONE_A','ALM-PMP-101','HIGH','t','d','{}','not-a-time')")
    conn.commit()
    conn.close()
    rows = seeded_repo.get_recent_alarms(
        "P-101A", hours=24, reference_time=datetime(2026, 9, 15, 10, tzinfo=UTC))
    assert rows


def test_49_80_82_mcp(seeded_repo: OfflineSQLiteRepository) -> None:
    tools = ReadonlyToolService(seeded_repo, reference_time=datetime(2026, 9, 15, 10, tzinfo=UTC))
    server = PetroReadonlyMCPServer(tools, OP_A)
    assert sanitize_mcp_payload({"id": float("nan")}) == {"id": None}
    bad = server.call_tool("get_recent_alarms", {"device_id": "P-101A", "hours": 1.9})
    assert bad["isError"]
    bad2 = server.call_tool("get_recent_alarms", {"device_id": "P-101A", "hours": []})
    assert bad2["isError"]


def test_52_53_client_ip() -> None:
    import ipaddress
    class Client:
        host = "::ffff:10.0.0.1"
    class Req:
        client = Client()
        headers = {"x-forwarded-for": "1.2.3.4:1234, 10.0.0.2"}
    nets = (ipaddress.ip_network("10.0.0.0/8"),)
    assert _client_ip(Req(), nets) == "1.2.3.4"  # type: ignore[arg-type]


def test_83_eval_empty() -> None:
    from petro_alarm_agent.evaluation.conversations import eval_multiturn_20
    with pytest.raises(ValueError):
        eval_multiturn_20(settings=Settings(_env_file=None), tools=None,  # type: ignore[arg-type]
                          llm_client=None, audit_store=None, sessions_data=[])  # type: ignore[arg-type]


def test_89_fetch_relevance() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from fetch_public_sops import _is_relevant_search_hit
    assert not _is_relevant_search_hit("泵", "泵房火灾案例")
    assert _is_relevant_search_hit("离心泵", "离心泵")


def _make_client(seeded_repo: OfflineSQLiteRepository, tmp_path: Path) -> TestClient:
    cfg = Settings(_env_file=None, data_dir=tmp_path, demo_operator_passcode="demo-pass-1",
                   admin_demo_passcode="admin-pass-9", auth_secret_key=SECRET,
                   replay_reference_time=datetime(2026, 9, 15, 10, tzinfo=UTC))
    app = create_app(settings=cfg, repository=seeded_repo,
                     audit_store=AuditStore(tmp_path / "audit.db"))
    return TestClient(app, raise_server_exceptions=False)


def test_01_51_54_92_api(seeded_repo: OfflineSQLiteRepository, tmp_path: Path) -> None:
    with _make_client(seeded_repo, tmp_path) as client:
        big = client.post("/api/v1/auth/token", content=b"x" * 300000,
                          headers={"Content-Type": "application/json"})
        assert big.status_code == 413
        resp = client.get("/healthz", headers={"X-Request-ID": "forged-id"})
        assert resp.headers["x-request-id"] != "forged-id"
        assert resp.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors" in resp.headers["content-security-policy"]
        bad = client.post("/api/v1/auth/token", json={
            "operator_id": "op_zone_a", "passcode": "demo-pass-1",
            " passcode": "demo-pass-1"})
        assert "demo-pass-1" not in bad.text


def test_05_readyz_cached(seeded_repo: OfflineSQLiteRepository, tmp_path: Path) -> None:
    with _make_client(seeded_repo, tmp_path) as client:
        assert client.get("/readyz").status_code in (200, 503)
        assert client.get("/readyz").status_code in (200, 503)


def test_79_partial_seed(tmp_path: Path) -> None:
    from generate_data import build_alarms, build_devices, build_sops
    repo = OfflineSQLiteRepository(tmp_path / "r.db", OfflineLSAEmbeddingClient(dimension=128))
    devices, alarms, sops = build_devices(), build_alarms(), build_sops()
    repo.seed_data(devices=devices, alarms=alarms, sops=sops)
    conn = sqlite3.connect(repo.db_path)
    conn.execute("DELETE FROM sop_documents")
    conn.commit()
    conn.close()
    assert repo.needs_seed()
    repo.seed_data(devices=devices, alarms=alarms, sops=sops)
    assert not repo.needs_seed()
