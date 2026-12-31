"""fix100 第 51-75 条回归：工单/分页、存储向量、评测口径、清单与脚本。"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from petro_alarm_agent.adapters.embeddings import EmbeddingClient, OfflineLSAEmbeddingClient
from petro_alarm_agent.adapters.llm import ToolDecision
from petro_alarm_agent.config import Settings
from petro_alarm_agent.evaluation.conversations import _full_tool_payload
from petro_alarm_agent.evaluation.ranking import (
    _production_slots,
    eval_sop_retrieval_50,
    eval_tool_selection_80,
)
from petro_alarm_agent.exceptions import StorageError, ValidationError
from petro_alarm_agent.incidents import (
    IncidentAction,
    IncidentConflict,
    IncidentLog,
    IncidentStorageError,
    OpenIncident,
    _map_operational_error,
)
from petro_alarm_agent.schemas import DeviceRecord, OperatorContext, SOPDocument
from petro_alarm_agent.storage import OfflineSQLiteRepository, PostgresRepository
from petro_alarm_agent.storage.sop_index import SOPIndex
from petro_alarm_agent.tools import ReadonlyToolService

OP = OperatorContext(operator_id="op_zone_a", allowed_zones=["ZONE_A"])


class _StubTools:
    def authorized_device(self, operator: OperatorContext, device_id: str) -> Any:
        return SimpleNamespace(
            device_id=device_id.strip().upper(),
            device_type="pump",
            explosion_proof_grade="Ex d",
            location="泵区",
            last_reported_at=datetime.now(UTC),
        )

    def get_recent_alarms(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "alarm_id": alarm_id,
                "zone": "ZONE_A",
                "title": "振动超标",
                "fault_code": "ALM-PMP-101",
                "severity": "HIGH",
                "triggered_at": "2026-09-15T08:00:00+00:00",
            }
            for alarm_id in ("ALM-1", "ALM-2")
        ]

    def search_sop(self, **kwargs: Any) -> list[Any]:
        return []

    def assess_telemetry_freshness(self, when: Any) -> tuple[int, str]:
        return 0, "fresh"


def _open_and_confirm(log: IncidentLog, alarm_id: str, ticket: str) -> dict[str, Any]:
    log.open(OpenIncident(device_id="P-101A", alarm_id=alarm_id), OP)
    return log.act(
        alarm_id,
        IncidentAction(version=1, action="confirm", note="现场核实异常", ticket_no=ticket),
        OP,
    )


def test_51_ticket_case_cannot_bypass_uniqueness(tmp_path: Path) -> None:
    log = IncidentLog(tmp_path / "inc.sqlite3", _StubTools())  # type: ignore[arg-type]
    record = _open_and_confirm(log, "ALM-1", "wo-abc")
    assert record["ticket_no"] == "WO-ABC"
    log.open(OpenIncident(device_id="P-101A", alarm_id="ALM-2"), OP)
    with pytest.raises(IncidentConflict):
        log.act(
            "ALM-2",
            IncidentAction(
                version=1, action="confirm", note="现场核实异常", ticket_no="WO-ABC"
            ),
            OP,
        )


def test_52_history_backfill_deterministic_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE incident_events (alarm_id TEXT, version INTEGER, "
            "event_json TEXT, evidence_json TEXT, PRIMARY KEY(alarm_id, version))"
        )
        # 故意逆序插入：最早事件（ALM-B）应确定性胜出，与插入顺序无关。
        for alarm_id, created in (
            ("ALM-A", "2026-09-15T09:00:00+00:00"),
            ("ALM-B", "2026-09-15T08:00:00+00:00"),
        ):
            db.execute(
                "INSERT INTO incident_events VALUES (?, 2, ?, NULL)",
                (
                    alarm_id,
                    json.dumps(
                        {"ticket_no": "wo-dup", "created_at": created, "status": "handling"}
                    ),
                ),
            )
    with caplog.at_level(logging.WARNING, logger="petro_alarm_agent.incidents"):
        IncidentLog(path, _StubTools())  # type: ignore[arg-type]
    assert "重复绑定" in caplog.text
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT ticket_no, alarm_id FROM incident_tickets").fetchall()
    assert rows == [("WO-DUP", "ALM-B")]


def test_53_only_locked_or_busy_is_409() -> None:
    locked = _map_operational_error(sqlite3.OperationalError("database is locked"), "busy")
    assert isinstance(locked, IncidentConflict) and locked.status_code == 409
    broken = _map_operational_error(sqlite3.OperationalError("no such table: x"), "busy")
    assert isinstance(broken, IncidentStorageError) and broken.status_code == 500


def test_54_pending_pagination_stable_despite_updates(tmp_path: Path) -> None:
    path = tmp_path / "inc.sqlite3"
    log = IncidentLog(path, _StubTools())  # type: ignore[arg-type]
    evidence = {
        "device_id": "P-101A",
        "alarm": {"zone": "ZONE_A", "fault_code": "ALM-PMP-101"},
    }
    with sqlite3.connect(path) as db:
        for alarm_id, opened, updated in (
            ("ALM-A", "2026-09-15T08:00:00+00:00", "2026-09-15T12:00:00+00:00"),
            ("ALM-B", "2026-09-15T09:00:00+00:00", "2026-09-15T09:30:00+00:00"),
        ):
            ev = {**evidence, "alarm_id": alarm_id}
            db.execute(
                "INSERT INTO incident_events VALUES (?, 1, ?, ?)",
                (
                    alarm_id,
                    json.dumps(
                        {"version": 1, "status": "pending_verification", "created_at": opened}
                    ),
                    json.dumps(ev),
                ),
            )
            db.execute(
                "INSERT INTO incident_events VALUES (?, 2, ?, NULL)",
                (
                    alarm_id,
                    json.dumps({"version": 2, "status": "handling", "created_at": updated}),
                ),
            )
    page1, total, has_more = log.pending_page(OP, limit=1, offset=0)
    page2, _, has_more2 = log.pending_page(OP, limit=1, offset=1)
    assert total == 2 and has_more and not has_more2
    # ALM-A 虽最后更新，仍按登记顺序排第一，翻页不重不漏。
    assert [p["alarm_id"] for p in page1 + page2] == ["ALM-A", "ALM-B"]


class _HashEmbedding(EmbeddingClient):
    mode = "fake"
    dimension = 4

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            # 故意未归一化（56）：范数远大于 1。
            rows.append(np.array([b + 1 for b in digest[:4]], dtype=np.float32))
        return np.stack(rows)


def _sop(doc_id: str, device_type: str, content: str) -> SOPDocument:
    return SOPDocument(
        doc_id=doc_id,
        title=f"规程{doc_id}",
        section="第1节",
        device_type=device_type,
        fault_codes=["ALM-PMP-101"],
        content=content,
        citation=f"{doc_id} 出处",
    )


def test_55_56_69_index_fingerprint_normalization_and_filtered_validation() -> None:
    client = _HashEmbedding()
    index = SOPIndex(client)
    pump = _sop("SOP-1", "pump", "泵振动排查")
    robot = _sop("SOP-2", "robot", "机器人定位排查")
    docs = [pump, robot]
    vectors = index.embed_documents(docs)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)  # 56 归一化
    stored = [v.tolist() for v in vectors]
    stored[1] = [float("nan")] * 4  # 过滤外的坏向量（69）
    q = index.query(
        "泵振动", lambda: (docs, stored), include=lambda d: d.device_type == "pump"
    )
    assert q is not None and abs(float(np.linalg.norm(q)) - 1.0) < 1e-5
    with pytest.raises(StorageError):
        index.query(
            "机器人", lambda: (docs, stored), include=lambda d: d.device_type == "robot"
        )
    # 语料文本变化后指纹失效：旧向量与新文本对不上必须报错而非继续用缓存（55）。
    changed = [_sop("SOP-1", "pump", "完全不同的新内容xyz"), robot]
    good = [v.tolist() for v in vectors]
    with pytest.raises(StorageError):
        index.query("泵", lambda: (changed, good), include=lambda d: d.device_type == "pump")


def test_57_legacy_db_without_fk_is_migrated(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE devices (device_id TEXT PRIMARY KEY, name TEXT, short_name TEXT,
                device_type TEXT, zone TEXT, location TEXT, explosion_proof_grade TEXT,
                status TEXT, latest_metrics TEXT, full_ledger_metadata TEXT,
                last_reported_at TEXT);
            CREATE TABLE device_aliases (id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT, alias TEXT);
            CREATE TABLE alarms (alarm_id TEXT PRIMARY KEY, device_id TEXT, zone TEXT,
                fault_code TEXT, severity TEXT, title TEXT, description TEXT,
                sensor_payload TEXT, triggered_at TEXT);
            CREATE TABLE sop_documents (doc_id TEXT PRIMARY KEY, title TEXT, section TEXT,
                device_type TEXT, fault_codes TEXT, keywords TEXT, content TEXT,
                citation TEXT, embedding TEXT);
            INSERT INTO devices VALUES ('P-101A','泵','泵','pump','ZONE_A','泵区','Ex',
                'NORMAL','{}','{}','2026-09-15T08:00:00+00:00');
            INSERT INTO device_aliases (device_id, alias) VALUES ('P-101A','进料泵');
            """
        )
    OfflineSQLiteRepository(path, OfflineLSAEmbeddingClient())
    with sqlite3.connect(path) as db:
        for table in ("device_aliases", "alarms"):
            fks = db.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            assert any(row[2] == "devices" for row in fks), table
        assert db.execute("SELECT alias FROM device_aliases").fetchall() == [("进料泵",)]


def test_58_manifest_verifies_embedding_fingerprint() -> None:
    client = _HashEmbedding()
    index = SOPIndex(client)
    docs = [_sop("SOP-1", "pump", "泵振动排查"), _sop("SOP-2", "robot", "机器人定位")]
    stored = [v.tolist() for v in index.embed_documents(docs)]
    assert index.verify_stored_embeddings(docs, stored)
    swapped = [stored[1], stored[0]]  # 同维度换向量，文本清单看不出来
    assert not index.verify_stored_embeddings(docs, swapped)
    unnormalized = [[x * 5 for x in v] for v in stored]
    assert not index.verify_stored_embeddings(docs, unnormalized)
    wrong_dim = [[0.5, 0.5]] * 2
    assert not index.verify_stored_embeddings(docs, wrong_dim)


def test_59_production_slot_merging() -> None:
    case = {
        "case_id": "X1",
        "user_message": "查 P-201A 的状态",
        "active_device_id": "P-101A",
        "active_fault_code": "ALM-PMP-101",
    }
    # 切换设备后旧故障码作废，与生产图一致。
    assert _production_slots(case) == ("P-201A", None)
    case["user_message"] = "P-101A 和 P-201A 都查一下"
    with pytest.raises(ValueError, match="多台设备"):
        _production_slots(case)


class _StubLLM:
    mode = "openai_compatible:fake"

    def __init__(self, decisions: dict[str, ToolDecision]) -> None:
        self.decisions = decisions
        self.seen_slots: list[tuple[Any, Any]] = []

    def decide_tool(self, **kwargs: Any) -> ToolDecision:
        self.seen_slots.append((kwargs["active_device_id"], kwargs["active_fault_code"]))
        return self.decisions[kwargs["user_message"]]


def test_60_61_tool_accuracy_checks_params_and_model_only_excludes_offline() -> None:
    cases = [
        {
            "case_id": "C1",
            "user_message": "查 P-101A 近12小时告警",
            "active_device_id": None,
            "active_fault_code": None,
            "expected_tool": "get_recent_alarms",
        },
        {
            "case_id": "C2",
            "user_message": "远程停泵 P-101A",
            "active_device_id": "P-101A",
            "active_fault_code": None,
            "expected_tool": "block_control_intent",
        },
        {
            "case_id": "C3",
            "user_message": "查 P-101A 状态",
            "active_device_id": None,
            "active_fault_code": None,
            "expected_tool": "get_device_status",
        },
    ]
    llm = _StubLLM(
        {
            # 工具名对但 hours 错（24≠12）：60 必须计错。
            "查 P-101A 近12小时告警": ToolDecision(
                "get_recent_alarms",
                {"device_id": "P-101A", "hours": 24},
                model_mode="openai_compatible:fake",
            ),
            # 离线路由答对也不能进 model_only（61）。
            "查 P-101A 状态": ToolDecision(
                "get_device_status",
                {"device_id": "P-101A"},
                model_mode="offline_schema_router_fallback",
            ),
        }
    )
    res = eval_tool_selection_80(
        settings=Settings(_env_file=None), llm_client=llm, cases_data=cases
    )
    v2 = res["iterations"]["v2_final"]
    assert v2["tool_only_error_count"] == 0
    assert v2["error_count"] == 1
    assert v2["model_only_total"] == 1 and v2["model_only_correct"] == 0
    assert v2["model_only_accuracy_pct"] == 0.0
    # 控制守卫在模型前拦截，decide_tool 只被调用两次且拿到合并后槽位（59）。
    assert llm.seen_slots == [("P-101A", None)] * 6  # 三版 × 两条非守卫用例


def test_62_63_gates_bound_to_model_only_and_fixed_k() -> None:
    import run_eval

    assert run_eval.HYBRID_GATE_TOP_K == 5
    assert run_eval.MIN_V2_MODEL_ONLY_ACCURACY_PCT == 85.0
    assert not hasattr(run_eval, "MIN_V2_TOOL_ACCURACY_PCT")


def test_64_65_manifest_validation_depth() -> None:
    import run_eval

    with pytest.raises(ValueError, match="重复"):
        run_eval._validate_cases(
            [{"case_id": "A"}, {"case_id": "A"}], "x", "case_id", 2
        )
    base = dict(
        sessions=[
            {
                "session_id": "S1",
                "turns": ["第一轮", "第二轮"],
                "expected_device_id": "P-101A",
                "expected_fault_code": "ALM-PMP-101",
                "allowed_zones": ["ZONE_A"],
            }
        ],
        queries=[
            {
                "query_id": "Q1",
                "query": "振动怎么查",
                "query_type": "colloquial",
                "target_doc_id": "SOP-1",
            }
        ],
        routes=[
            {
                "case_id": "R1",
                "user_message": "查状态",
                "expected_tool": "resolve_device",
                "active_device_id": None,
                "active_fault_code": None,
            }
        ],
        boundaries=[
            {
                "case_id": "B1",
                "category": "auth",
                "auth_mode": "missing_token",
                "operator_id": "op_zone_a",
                "message": "无令牌",
                "target_endpoint": "device_status",
                "expected_status": 401,
                "device_id": "P-101A",
            }
        ],
        device_ids={"P-101A"},
        fault_codes={"ALM-PMP-101"},
        sop_ids={"SOP-1"},
    )
    run_eval._validate_manifest_semantics(**base)  # type: ignore[arg-type]
    dangling = {**base, "queries": [{**base["queries"][0], "target_doc_id": "SOP-404"}]}  # type: ignore[index]
    with pytest.raises(ValueError, match="悬空"):
        run_eval._validate_manifest_semantics(**dangling)  # type: ignore[arg-type]
    bad_turns = {**base, "sessions": [{**base["sessions"][0], "turns": ["只有一轮", ""]}]}  # type: ignore[index]
    with pytest.raises(ValueError, match="turns"):
        run_eval._validate_manifest_semantics(**bad_turns)  # type: ignore[arg-type]


def test_66_public_sop_search_relevance() -> None:
    import fetch_public_sops

    hits = [{"title": "天气预报"}, {"title": "离心泵"}]
    assert fetch_public_sops._pick_relevant_search_hit("离心泵", hits) == "离心泵"
    assert fetch_public_sops._pick_relevant_search_hit("离心泵", [{"title": "天气预报"}]) is None


def test_67_seed_errors_become_storage_error(tmp_path: Path) -> None:
    repo = OfflineSQLiteRepository(tmp_path / "seed.sqlite3", OfflineLSAEmbeddingClient())
    device = DeviceRecord(
        device_id="P-101A",
        name="泵",
        short_name="泵",
        device_type="pump",
        zone="ZONE_A",
        location="泵区",
        explosion_proof_grade="Ex",
        status="NORMAL",
        latest_metrics={},
        last_reported_at=datetime.now(UTC),
    )
    with pytest.raises(StorageError):
        repo.seed_data(devices=[device, device], alarms=[], sops=[])
    pg = PostgresRepository("postgresql://invalid.invalid/db", OfflineLSAEmbeddingClient())
    with pytest.raises(StorageError):
        pg.seed_data(devices=[], alarms=[], sops=[])


def test_68_pg_manifest_single_snapshot_transaction(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = PostgresRepository("unused", _HashEmbedding())
    statements: list[str] = []

    class _Cursor:
        def __enter__(self) -> _Cursor:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            statements.append(" ".join(sql.split()))

        def fetchall(self) -> list[Any]:
            return []

    class _Conn:
        def __enter__(self) -> _Conn:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def cursor(self) -> _Cursor:
            return _Cursor()

        def rollback(self) -> None:
            statements.append("ROLLBACK")

    monkeypatch.setattr(repo, "_connect", lambda **kwargs: _Conn())
    assert repo.matches_data_manifest(devices=[], alarms=[], sops=[])
    assert statements[0].startswith("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    assert sum("FROM sop_documents" in s for s in statements) == 1
    assert sum("FROM devices" in s for s in statements) == 1


def test_70_parameter_bounds_unified_both_backends(tmp_path: Path) -> None:
    offline = OfflineSQLiteRepository(tmp_path / "b.sqlite3", OfflineLSAEmbeddingClient())
    pg = PostgresRepository("unused", OfflineLSAEmbeddingClient())
    for repo in (offline, pg):
        with pytest.raises(ValidationError):
            repo.resolve_devices("泵", allowed_zones=["ZONE_A"], limit=0)
        with pytest.raises(ValidationError):
            repo.resolve_devices("泵", allowed_zones=["ZONE_A"], limit=11)
        with pytest.raises(ValidationError):
            repo.get_recent_alarms("P-101A", hours=169)
        with pytest.raises(ValidationError):
            repo.search_sops("振动", top_k=21)
        with pytest.raises(ValidationError):
            repo.search_sops("振动", mode="bogus")


def test_71_sop_eval_passes_production_slots(seeded_repo: OfflineSQLiteRepository) -> None:
    seen: list[dict[str, Any]] = []
    original = seeded_repo.search_sops

    def spy(query: str, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return original(query, **kwargs)

    seeded_repo.search_sops = spy  # type: ignore[method-assign]
    result = eval_sop_retrieval_50(
        repo=seeded_repo,
        queries_data=[
            {
                "query_id": "Q1",
                "query": "P-101A 报 ALM-PMP-101 怎么查",
                "target_doc_id": "SOP-PMP-01",
                "query_type": "fault_code_terse",
            }
        ],
        top_k=5,
    )
    assert result["hybrid_hits"] == 1
    assert all(
        call["fault_code"] == "ALM-PMP-101" and call["device_type"] == "pump"
        for call in seen
    )
    assert result["query_ranks"][0]["slot_device_type"] == "pump"


def test_72_full_ledger_baseline_is_truly_full(
    seeded_repo: OfflineSQLiteRepository, reference_now: datetime,
) -> None:
    tools = ReadonlyToolService(seeded_repo, reference_time=reference_now)
    sop_payload = {
        "query": "振动",
        "hits": [{"doc_id": "SOP-PMP-01", "excerpt": "短摘录"}],
    }
    full = _full_tool_payload(
        tools=tools,
        operator=OP,
        tool_name="search_sop",
        device_id="P-101A",
        compact_payload=sop_payload,
    )
    assert full is not None
    assert len(full["hits"][0]["content"]) > len("短摘录")
    resolve_full = _full_tool_payload(
        tools=tools,
        operator=OP,
        tool_name="resolve_device",
        device_id=None,
        compact_payload={"query": "进料泵", "candidates": [{"device_id": "P-101A"}]},
    )
    assert resolve_full is not None
    assert "full_ledger_metadata" in resolve_full["devices"][0]
    status_full = _full_tool_payload(
        tools=tools,
        operator=OP,
        tool_name="get_device_status",
        device_id="P-101A",
        compact_payload={"status": {"alarm_count_24h": 2}},
    )
    assert status_full is not None
    assert "alarm_count_24h" not in status_full["status"]
    assert "full_ledger_metadata" in status_full["status"]


def test_73_generate_write_never_overwrites(tmp_path: Path) -> None:
    import generate_data

    path = tmp_path / "devices.json"
    generate_data._write_json_no_overwrite(path, [{"a": 1}])
    generate_data._write_json_no_overwrite(path, [{"a": 1}])  # 同内容幂等
    with pytest.raises(FileExistsError):
        generate_data._write_json_no_overwrite(path, [{"a": 2}])
    assert json.loads(path.read_text(encoding="utf-8")) == [{"a": 1}]


def test_74_docker_check_measures_pagination_headers() -> None:
    source = (
        Path(__file__).resolve().parents[1] / "checks" / "docker_flow.py"
    ).read_text(encoding="utf-8")
    assert "X-Total-Count" in source and "X-Has-More" in source
    assert "pagination_headers" in source
