"""Offline regression checks for ordinary data consistency and package setup."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from petro_alarm_agent.adapters.embeddings import (
    EmbeddingClient,
    OfflineLSAEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
)
from petro_alarm_agent.config import Settings
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import AlarmRecord, SOPDocument
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.storage.offline_store import OfflineSQLiteRepository
from petro_alarm_agent.storage.postgres_store import PostgresRepository
from petro_alarm_agent.storage.sop_index import SOPIndex


def _doc(doc_id: str) -> SOPDocument:
    return SOPDocument(
        doc_id=doc_id,
        title="sample",
        section="one",
        device_type="sample",
        content="sample text " + doc_id,
        citation="sample",
    )


@pytest.mark.parametrize("repository_class", [OfflineSQLiteRepository, AuditStore])
def test_connection_initialization_failure_closes_handle(monkeypatch, repository_class, tmp_path):
    repo = object.__new__(repository_class)
    repo.db_path = tmp_path / "store.sqlite3"
    conn = Mock()
    conn.execute.side_effect = sqlite3.OperationalError("temporary configuration failure")
    monkeypatch.setattr(sqlite3, "connect", lambda *_args, **_kwargs: conn)
    with pytest.raises(sqlite3.OperationalError):
        repo._connect()
    conn.close.assert_called_once_with()


def test_old_sqlite_schema_seed_rejects_missing_device(tmp_path):
    path = tmp_path / "old.sqlite3"
    # Existing databases are not rewritten by CREATE TABLE IF NOT EXISTS.
    with sqlite3.connect(path) as conn:
        conn.execute("""
            CREATE TABLE alarms (
                alarm_id TEXT PRIMARY KEY, device_id TEXT NOT NULL,
                zone TEXT NOT NULL, fault_code TEXT NOT NULL, severity TEXT NOT NULL,
                title TEXT NOT NULL, description TEXT NOT NULL, sensor_payload TEXT NOT NULL,
                triggered_at TEXT NOT NULL
            )
        """)
    repo = OfflineSQLiteRepository(path, OfflineLSAEmbeddingClient())
    alarm = AlarmRecord(
        alarm_id="sample",
        device_id="X-101",
        zone="ZONE_A",
        fault_code="ABC-DEF-101",
        severity="LOW",
        title="sample",
        description="sample",
        triggered_at=datetime.now(UTC),
    )
    with pytest.raises(StorageError, match="未在设备台账"):
        repo.seed_data(devices=[], alarms=[alarm], sops=[])
    assert repo.is_empty()


def test_remote_embedding_finite_large_numbers_normalize():
    client = OpenAICompatibleEmbeddingClient(
        base_url="http://localhost", api_key="", model="sample", dimension=2, strict=True
    )
    result = client._parse_response_vectors(
        {"data": [{"index": 0, "embedding": [1.0e30, 1.0e30]}]}, 1
    )
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[2**-0.5, 2**-0.5]], rtol=1e-6)


class _ExampleEmbedding(EmbeddingClient):
    dimension = 2

    def embed_texts(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32).reshape(-1, 2)


def test_sop_index_rejects_later_vector_space_mismatch():
    index = SOPIndex(_ExampleEmbedding())
    docs = [_doc("A"), _doc("B")]
    # All stored values are finite, first matches, second differs.
    with pytest.raises(StorageError, match="向量模型不一致"):
        index.query("sample", lambda: (docs, [[1.0, 0.0], [0.0, 1.0]]))


def test_sop_index_rejects_query_dimension_change():
    client = _ExampleEmbedding()
    index = SOPIndex(client)
    client.embed_query = lambda _text: np.asarray([1.0, 0.0, 0.0])
    with pytest.raises(StorageError, match="查询向量维度"):
        index.query("sample", lambda: ([_doc("A")], [[1.0, 0.0]]))


def test_pg_manifest_all_rows_read_in_single_transaction(monkeypatch):
    repo = PostgresRepository("unused", _ExampleEmbedding())
    sop = _doc("A")
    calls = []
    answers = iter([[{**sop.model_dump(), "embedding": "[1,0]"}], [], [], []])

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def execute(self, sql, *_args):
            calls.append(" ".join(sql.split()))

        def fetchall(self):
            return next(answers)

    class Connection:
        def cursor(self):
            return Cursor()

        def rollback(self):
            calls.append("ROLLBACK")

    connection_count = 0

    @contextmanager
    def connect():
        nonlocal connection_count
        connection_count += 1
        yield Connection()

    monkeypatch.setattr(repo, "_connect", connect)
    assert repo.matches_data_manifest(devices=[], alarms=[], sops=[sop])
    assert connection_count == 1
    assert calls[-1] == "ROLLBACK"
    assert calls[0] == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
    assert [
        name
        for name in ("sop_documents", "devices", "device_aliases", "alarms")
        if any(f"FROM {name} " in call for call in calls)
    ] == ["sop_documents", "devices", "device_aliases", "alarms"]


def test_generator_does_not_overwrite_a_file_published_concurrently(tmp_path, monkeypatch):
    from generate_data import _atomic_write_json

    path = tmp_path / "samples.json"
    real_link = os.link

    def concurrent_write(source, target):
        Path(target).write_text('{"different": true}', encoding="utf-8")
        return real_link(source, target)

    monkeypatch.setattr(os, "link", concurrent_write)
    with pytest.raises(FileExistsError):
        _atomic_write_json(path, {"expected": True})
    assert json.loads(path.read_text()) == {"different": True}
    assert not list(tmp_path.glob(".*.tmp"))


def test_generator_rejects_mismatched_new_public_manifest(tmp_path):
    from generate_data import generate_all

    (tmp_path / "public_sops_sources.json").write_text(
        json.dumps({"sops_sha256": "not-the-corpus-hash"}), encoding="utf-8"
    )
    (tmp_path / "sops.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="来源清单不匹配"):
        generate_all(tmp_path)
    assert not (tmp_path / "devices.json").exists()


def test_default_offline_database_follows_configured_data_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("OFFLINE_DB_PATH", raising=False)
    cfg = Settings(_env_file=None, data_dir=tmp_path)
    assert cfg.offline_db_path == tmp_path / "petro_alarm.sqlite3"
    explicit = tmp_path / "explicit.sqlite3"
    cfg = Settings(_env_file=None, data_dir=tmp_path, offline_db_path=explicit)
    assert cfg.offline_db_path == explicit


def test_public_fetch_manifest_binds_the_actual_written_corpus(tmp_path, monkeypatch):
    import fetch_public_sops

    # Local neutral fixture: no network calls or production content.
    monkeypatch.setattr(
        fetch_public_sops,
        "PUBLIC_SOP_MAPPING",
        [
            (
                "DOC-1",
                "Sample title",
                "1",
                "sample",
                "ABC-DEF-101",
                "Sample article",
                ("sample",),
                "Reference note",
            )
        ],
    )
    article = {
        "resolved_title": "Sample article",
        "url": "https://example.invalid/sample",
        "revid": 1,
        "rev_timestamp": "2026-01-01",
        "extract": "这是用于离线测试的完整示例句子。",
    }
    monkeypatch.setattr(
        fetch_public_sops, "_fetch_wiki_batch", lambda titles: {title: article for title in titles}
    )
    manifest = fetch_public_sops.fetch_and_build_public_sops(tmp_path)
    from fixtures.manifest import canonical_json_sha256

    assert manifest["sops_sha256"] == canonical_json_sha256(
        json.loads((tmp_path / "sops.json").read_text(encoding="utf-8"))
    )


def test_eval_rejects_a_source_manifest_from_different_corpus(tmp_path, monkeypatch):
    import shutil

    import run_eval

    data_dir = tmp_path / "input"
    shutil.copytree(Path(__file__).resolve().parents[1] / "data", data_dir)
    manifest = data_dir / "public_sops_sources.json"
    source = json.loads(manifest.read_text(encoding="utf-8"))
    source["sops_sha256"] = "not-the-supplied-corpus-hash"
    manifest.write_text(json.dumps(source), encoding="utf-8")
    cfg = Settings(
        _env_file=None,
        app_env="development",
        data_dir=data_dir,
        storage_backend="offline",
        embedding_mode="offline",
        llm_mode="mock",
    )
    monkeypatch.setattr(run_eval, "get_settings", lambda: cfg)

    def unexpected_repository(*args, **kwargs):
        pytest.fail("Mismatched source provenance must be rejected before repository creation")

    monkeypatch.setattr(run_eval, "create_repository", unexpected_repository)
    with pytest.raises(ValueError, match="来源清单不匹配"):
        run_eval.run_all_evaluations(tmp_path / "output")



def test_sop_index_revalidates_when_selected_documents_change():
    index = SOPIndex(_ExampleEmbedding())
    docs = [_doc("A"), _doc("B")]
    def corpus():
        return docs, [[1.0, 0.0], [0.0, 1.0]]

    np.testing.assert_allclose(index.query("sample", corpus, include=lambda doc: doc.doc_id == "A"), [1, 0])
    with pytest.raises(StorageError, match="向量模型不一致"):
        index.query("sample", corpus, include=lambda doc: doc.doc_id == "B")


def test_generator_publishes_complete_json_and_same_content_is_idempotent(tmp_path, monkeypatch):
    from generate_data import _atomic_write_json
    path = tmp_path / "samples.json"
    expected = {"data": list(range(100))}
    real_link = os.link
    seen = []
    def inspect_link(source, target):
        seen.append(json.loads(Path(source).read_text(encoding="utf8")))
        assert seen[-1] == expected
        return real_link(source, target)

    monkeypatch.setattr(os, "link", inspect_link)
    assert not path.exists()
    _atomic_write_json(path, expected)
    _atomic_write_json(path, expected)
    assert seen == [expected, expected]
    assert json.loads(path.read_text(encoding="utf8")) == expected
    assert not list(tmp_path.glob(".*.tmp"))


def test_sop_index_rejects_non_matrix_encoder_response():
    client = _ExampleEmbedding()
    client.embed_texts = lambda _texts: np.array([1.0, 0.0], dtype=np.float32)
    index = SOPIndex(client)
    with pytest.raises(StorageError, match="向量模型不一致"):
        index.query("sample", lambda: ([_doc("A")], [[1.0, 0.0]]))
