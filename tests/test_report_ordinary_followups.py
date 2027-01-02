import asyncio
from types import SimpleNamespace

import pytest

from petro_alarm_agent.agent import sessions
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.config import Settings
from petro_alarm_agent.schemas import OperatorContext


def test_empty_optional_session_db_environment_disables_persistence(monkeypatch):
    monkeypatch.setenv("SESSION_DB_PATH", "")
    cfg = Settings(_env_file=None)
    store = SessionStore(
        ttl_seconds=30, max_sessions=5, discard=lambda _: None, db_path=cfg.session_db_path
    )
    operator = OperatorContext(operator_id="fixture")
    with store.locked(operator, "fixture") as snap:
        snap.rolling_summary = "neutral local note"
    assert cfg.session_db_path is None
    assert store.inspect("fixture", operator).rolling_summary == "neutral local note"


def test_explicit_session_path_is_preserved(tmp_path, monkeypatch):
    path = tmp_path / "with space.sqlite3"
    monkeypatch.setenv("SESSION_DB_PATH", str(path))
    assert Settings(_env_file=None).session_db_path == path


def test_unicode_summary_roundtrip_and_serialization_failure_preserve_committed_state(
    tmp_path, monkeypatch
):
    path = tmp_path / "sessions.sqlite"
    operator = OperatorContext(operator_id="fixture")
    store = SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=path)
    before = "Café · Cafe\u0301 · 🌿"
    changed = "Résumé · 🌱"
    with store.locked(operator, "ordinary") as snap:
        snap.rolling_summary = before
    restarted = SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=path)
    assert restarted.inspect("ordinary", operator).rolling_summary == before
    real_dumps = sessions.json.dumps

    def failing_serializer(value, **kwargs):
        if isinstance(value, dict) and value.get("rolling_summary") == changed:
            raise UnicodeError("synthetic serializer failure")
        return real_dumps(value, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(sessions.json, "dumps", failing_serializer)
        with (
            pytest.raises(UnicodeError, match="synthetic serializer failure"),
            store.locked(operator, "ordinary") as snap,
        ):
            snap.rolling_summary = changed
    assert store.inspect("ordinary", operator).rolling_summary == before
    restored = SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=path)
    assert restored.inspect("ordinary", operator).rolling_summary == before
    with store.locked(operator, "ordinary") as snap:
        snap.rolling_summary = changed
    assert store.inspect("ordinary", operator).rolling_summary == changed


def test_service_readiness_observes_recent_adapter_mode_across_contexts(tmp_path, monkeypatch):
    from petro_alarm_agent.adapters.llm import OpenAICompatibleLLMClient
    from petro_alarm_agent.api import app as api

    client = OpenAICompatibleLLMClient(
        base_url="https://example.invalid", api_key="", model="fixture"
    )
    cfg = Settings(
        _env_file=None,
        app_env="development",
        llm_mode="auto",
        embedding_mode="offline",
        storage_backend="offline",
        data_dir=tmp_path,
    )
    repo = SimpleNamespace(backend_name="offline_sqlite")
    audit = SimpleNamespace(db_path=tmp_path / "audit.sqlite")
    embedding = SimpleNamespace(mode="offline_lsa")
    # No actual readiness probes or service connections.
    for name in ("_probe_storage", "_probe_audit", "_probe_writable"):
        monkeypatch.setattr(api, name, lambda *args: {"status": "ok", "critical": True})

    def llm_state():
        return api._collect_ready_checks(
            lifecycle_ready=True,
            cfg=cfg,
            repo=repo,
            audit=audit,
            llm=client,
            embedding_client=embedding,
        )["llm"]["status"]

    async def run():
        assert llm_state() == "ok"
        await asyncio.to_thread(
            setattr, client, "last_synthesis_mode", "offline_schema_router_fallback"
        )
        assert client.last_synthesis_mode == client.mode  # request-specific state remains local
        assert llm_state() == "degraded"
        await asyncio.to_thread(setattr, client, "last_synthesis_mode", client.mode)
        assert llm_state() == "ok"

    asyncio.run(run())
