"""Normal local regression checks for storage lifecycle and telemetry accounting."""

from __future__ import annotations

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from petro_alarm_agent.adapters.embeddings import OfflineLSAEmbeddingClient
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.api.app import _read_limited_body, create_app
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings
from petro_alarm_agent.incidents import IncidentLog
from petro_alarm_agent.schemas import ChatTurnResponse
from petro_alarm_agent.storage import OfflineSQLiteRepository, PostgresRepository
from petro_alarm_agent.storage import audit_store as audit_module


def test_audit_retention_migrates_existing_rows_and_tracks_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_module, "_MAX_EVENTS", 3)
    path = tmp_path / "audit.sqlite3"
    # Mimic pre-migration ordinary records, then reopen the repository.
    store = audit_module.AuditStore(path)
    original = [store.record(event_type="sample", operator_id="operator") for _ in range(2)]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TRIGGER audit_retention_insert")
        conn.execute("DROP TRIGGER audit_retention_delete")
        conn.execute("DROP TABLE audit_retention")
    store = audit_module.AuditStore(path)
    new = [store.record(event_type="sample", operator_id="operator") for _ in range(4)]
    assert {row["event_id"] for row in store.list_events()} == set(new[-3:])
    assert not set(original) & {row["event_id"] for row in store.list_events()}
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT event_count FROM audit_retention").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 3
    # A second initialization must not reset or duplicate the retained rows.
    assert len(audit_module.AuditStore(path).list_events()) == 3


def test_sqlite_repositories_set_wal_at_initialization_not_every_checkout(tmp_path, monkeypatch):
    stores = [
        audit_module.AuditStore(tmp_path / "audit.sqlite3"),
        OfflineSQLiteRepository(tmp_path / "data.sqlite3", OfflineLSAEmbeddingClient()),
        SessionStore(ttl_seconds=60, max_sessions=5, discard=lambda _: None,
                     db_path=tmp_path / "sessions.sqlite3"),
        IncidentLog(tmp_path / "incidents.sqlite3", Mock()),
    ]
    real_connect = sqlite3.connect
    statements = []

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    for store in stores:
        with closing(store._connect()) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert not any("journal_mode =" in sql.lower() for sql in statements)


@pytest.mark.asyncio
async def test_limited_body_collects_small_chunks_in_order():
    async def chunks(*values: bytes):
        for value in values:
            yield value

    assert await _read_limited_body(chunks(), 4) == b""
    assert await _read_limited_body(chunks(b"a", b"bc", b"", b"d"), 4) == b"abcd"
    assert await _read_limited_body(chunks(b"ab", b"cd"), 3) is None


def test_resume_response_counts_as_one_chat_turn_without_running_agent(seeded_repo, tmp_path, monkeypatch):
    cfg = Settings(app_env="development", llm_mode="mock", embedding_mode="offline",
                   storage_backend="offline", data_dir=tmp_path)
    auth = AuthService(secret_key="isolated-normal-telemetry-test-only")
    close = Mock(wraps=seeded_repo.close)
    monkeypatch.setattr(seeded_repo, "close", close)
    app = create_app(settings=cfg, repository=seeded_repo, auth_service=auth)
    monkeypatch.setattr(app.state.agent, "resume_interrupted_session", lambda **kwargs:
        ChatTurnResponse(session_id=kwargs["session_id"], answer="sample response",
                         input_tokens_estimate=7))
    headers = {"Authorization": f"Bearer {auth.issue_token_for_operator('op_zone_a')}"}
    with TestClient(app, headers=headers) as client:
        response = client.post("/api/v1/chat/resume", content=iter([
            b'{"session_id":"sample",', b'"ticket_no":"TEST-1"}',
        ]), headers={"Content-Type": "application/json"})
        assert response.status_code == 200
        assert response.json()["session_id"] == "sample"
        metrics = app.state.telemetry.snapshot()
        assert metrics["chat_turns_total"] == 1
        assert metrics["avg_input_tokens_per_turn"] == 7.0
        assert metrics["chat_failures_total"] == 0
    close.assert_called_once_with()


@pytest.mark.skipif(not os.getenv("TEST_POSTGRES_URL"), reason="requires isolated demo PostgreSQL")
def test_postgres_pool_reuse_rollback_and_long_timeout():
    repo = PostgresRepository(os.environ["TEST_POSTGRES_URL"], OfflineLSAEmbeddingClient())
    try:
        with repo._connect() as conn:
            pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            assert conn.execute("SHOW statement_timeout").fetchone()["statement_timeout"] == "5s"
        with pytest.raises(RuntimeError, match="ordinary application error"), repo._connect(long=True) as conn:
            assert conn.execute("SHOW statement_timeout").fetchone()["statement_timeout"] == "30s"
            raise RuntimeError("ordinary application error")
        with repo._connect() as conn:
            assert conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"] == pid
            assert conn.execute("SHOW statement_timeout").fetchone()["statement_timeout"] == "5s"
        # Ordinary parallel reads use the same bounded repository pool.
        with ThreadPoolExecutor(max_workers=4) as executor:
            assert all(executor.map(lambda _: repo.ping(), range(8)))
        assert repo._read_pool().get_stats()["pool_size"] <= 8
    finally:
        repo.close()
    assert not repo.ping()
