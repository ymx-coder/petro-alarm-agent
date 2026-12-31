"""Ordinary synthetic boundary matrix; no external services."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

import fetch_public_sops as fetch
import generate_data as generate
import run_eval
from fixtures.manifest import canonical_json_sha256, validate_source_manifest
from petro_alarm_agent.adapters.embeddings import (
    OfflineLSAEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
)
from petro_alarm_agent.evaluation.ranking import eval_sop_retrieval_50
from petro_alarm_agent.storage.sop_index import SOPIndex


@pytest.mark.parametrize(
    "left,right,equal",
    [
        ({"a": "蓝🌱", "b": [1, 2]}, {"b": [1, 2], "a": "蓝🌱"}, True),
        ([1, 2], [2, 1], False),
        ([], {}, False),
        ({"value": True}, {"value": 1}, False),
        ("蓝🌱", "蓝🍀", False),
    ],
)
def test_semantic_hash(left, right, equal):
    assert (canonical_json_sha256(left) == canonical_json_sha256(right)) is equal


def test_legacy_manifest_without_hash_is_valid():
    validate_source_manifest({"sources": []}, [])


def test_matching_manifest_accepts_empty_corpus():
    validate_source_manifest({"sops_sha256": canonical_json_sha256([])}, [])


def test_existing_json_with_reordered_fields_is_idempotent(tmp_path):
    path = tmp_path / "fixture.json"
    old = '{"b": 2, "a": "示例"}'
    path.write_text(old, encoding="utf-8")
    generate._write_json_no_overwrite(path, {"a": "示例", "b": 2})
    assert path.read_text(encoding="utf-8") == old


def test_existing_boolean_is_not_identical_to_numeric_value(tmp_path):
    path = tmp_path / "fixture.json"
    path.write_text('{"value": true}', encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate._write_json_no_overwrite(path, {"value": 1})
    assert json.loads(path.read_text(encoding="utf-8"))["value"] is True


def test_preflight_distinguishes_boolean_and_integer_before_batch_write(tmp_path, monkeypatch):
    existing = tmp_path / "sop_eval_50.json"
    existing.write_text('[{"value": true}]', encoding="utf-8")
    monkeypatch.setattr(generate, "get_settings", lambda: SimpleNamespace())
    for name in (
        "build_devices",
        "build_alarms",
        "build_sops",
        "build_multiturn_20",
        "build_tool_regression_80",
        "build_adversarial_20",
    ):
        monkeypatch.setattr(generate, name, lambda: [])
    monkeypatch.setattr(generate, "build_sop_eval_50", lambda: [{"value": 1}])
    called = []
    monkeypatch.setattr(
        generate, "create_embedding_client", lambda settings: called.append(settings)
    )
    monkeypatch.setattr(
        generate,
        "OfflineSQLiteRepository",
        lambda *args: SimpleNamespace(seed_data=lambda **kw: None),
    )
    with pytest.raises(FileExistsError):
        generate.generate_all(tmp_path)
    assert list(tmp_path.iterdir()) == [existing]
    assert not called


@pytest.mark.parametrize("value", ["", "蓝🌱\né\n"])
def test_atomic_report_unicode_round_trip(tmp_path, value):
    path = tmp_path / "report.txt"
    run_eval._atomic_write_text(path, value)
    assert path.read_text(encoding="utf-8") == value
    assert list(tmp_path.iterdir()) == [path]


def test_json_hash_uses_exact_read_bytes(tmp_path):
    path = tmp_path / "fixture.json"
    payload = '{"value": "蓝🌱"}\n'.encode()
    path.write_bytes(payload)
    value, digest = run_eval._read_json_and_sha256(path)
    assert value == {"value": "蓝🌱"}
    assert digest == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize(
    "writer,payload",
    [
        (fetch._atomic_write_json, {"text": "蓝🌱"}),
        (run_eval._atomic_write_text, "蓝🌱"),
        (generate._write_json_no_overwrite, {"text": "蓝🌱"}),
    ],
)
def test_ordinary_fsync_failure_keeps_previous_file(tmp_path, monkeypatch, writer, payload):
    path = tmp_path / "result"
    path.write_text("previous", encoding="utf-8")

    def fail(fd):
        raise OSError("synthetic disk write failure")

    monkeypatch.setattr("os.fsync", fail)
    with pytest.raises(OSError):
        writer(path, payload)
    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "text,budget,expected",
    [
        ("甲。乙。尾部", 4, "甲。乙。"),
        ("甲乙丙。丁。", 1, "丁。"),
        ("“示例。”尾部", 10, "“示例。”"),
        ("甲。乙丙丁。", 2, "甲。"),
    ],
)
def test_trim_complete_sentences(text, budget, expected):
    assert fetch._trim_to_sentences(text, budget) == expected


@pytest.mark.parametrize("value", ["", "未完成句", "  "])
def test_incomplete_text_is_rejected(value):
    with pytest.raises(ValueError):
        fetch._trim_to_sentences(value, 100)


def test_short_complete_excerpt():
    assert fetch._select_best_excerpt("样例完整句。", ("样例",), 100) == "样例完整句。"


def test_empty_index_returns_no_vector():
    index = SOPIndex(OfflineLSAEmbeddingClient(dimension=8))
    assert index.query("sample", lambda: ([], [])) is None
    assert index.embed_documents([]).shape == (0, 0)


def test_lsa_empty_batch_and_unicode_norm():
    client = OfflineLSAEmbeddingClient(dimension=8)
    assert client.embed_texts([]).shape == (0, 8)
    vector = client.embed_texts(["蓝🌱 café"])[0]
    assert np.isfinite(vector).all()
    np.testing.assert_allclose(np.linalg.norm(vector), 1.0, rtol=1e-6)


def test_lsa_reset_small_corpus_matches_fresh_client():
    client = OfflineLSAEmbeddingClient(dimension=8)
    client.fit_corpus(["alpha gamma", "beta delta", "gamma eta", "delta zeta", "epsilon alpha"])
    client.fit_corpus(["sample"])
    fresh = OfflineLSAEmbeddingClient(dimension=8)
    np.testing.assert_allclose(client.embed_query("blue café"), fresh.embed_query("blue café"))


def test_remote_parser_keeps_return_order():
    client = OpenAICompatibleEmbeddingClient(
        base_url="http://example.invalid", api_key="", model="sample", dimension=2
    )
    result = client._parse_response_vectors(
        {"data": [{"index": 1, "embedding": [0, 4]}, {"index": 0, "embedding": [3, 0]}]}, 2
    )
    np.testing.assert_allclose(result, [[1, 0], [0, 1]])
    assert result.dtype == np.float32


def test_rank_report_with_top_one_and_missing_result():
    class Repo:
        def search_sops(self, query, **kwargs):
            return [SimpleNamespace(doc_id="A")] if query == "sample first" else []

    result = eval_sop_retrieval_50(
        repo=Repo(),
        queries_data=[
            {
                "query_id": "q1",
                "query": "sample first",
                "target_doc_id": "A",
                "query_type": "sample",
            },
            {
                "query_id": "q2",
                "query": "sample second",
                "target_doc_id": "B",
                "query_type": "sample",
            },
        ],
        top_k=1,
    )
    assert result["vector_only_hits"] == result["hybrid_hits"] == 1
    assert result["ranking"]["vector_rank"]["mrr_at_k"] == 0.5
    assert len(result["hybrid_misses"]) == 1
