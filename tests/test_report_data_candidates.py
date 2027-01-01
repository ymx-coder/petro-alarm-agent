"""Synthetic ordinary data/cache and report publication checks."""

from types import SimpleNamespace

import numpy as np
import pytest

import run_eval
from petro_alarm_agent.adapters.embeddings import EmbeddingClient
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import SOPDocument
from petro_alarm_agent.storage.sop_index import SOPIndex


class ChangingEncoder(EmbeddingClient):
    dimension = 2
    mode = "normal"

    def embed_texts(self, texts):
        row = [1, 0] if self.mode == "normal" else [0, 1]
        return np.asarray([row for _ in texts], dtype=np.float32).reshape(-1, 2)


def sample_corpus():
    doc = SOPDocument(
        doc_id="A",
        title="Sample",
        section="1",
        device_type="sample",
        content="Ordinary sample",
        citation="sample",
    )
    return [doc], [[1, 0]]


def test_mode_change_before_query_invalidates_cached_validation():
    encoder = ChangingEncoder()
    index = SOPIndex(encoder)
    np.testing.assert_allclose(index.query("sample", sample_corpus), [1, 0])
    encoder.mode = "alternate"
    with pytest.raises(StorageError):
        index.query("sample", sample_corpus)


def test_mode_change_during_query_cannot_return_other_embedding_space():
    encoder = ChangingEncoder()
    index = SOPIndex(encoder)
    np.testing.assert_allclose(index.query("sample", sample_corpus), [1, 0])

    def switched(text):
        encoder.mode = "alternate"
        return np.asarray([0, 1], dtype=np.float32)

    encoder.embed_query = switched
    with pytest.raises(StorageError):
        index.query("sample", sample_corpus)


def test_empty_session_manifest_rejected_before_evaluation():
    with pytest.raises(ValueError):
        run_eval._validate_cases([], "multiturn_20", "session_id", 20)


@pytest.fixture
def inert_replay(monkeypatch, tmp_path):
    # No actual evaluator, repository, model, or service is executed.
    cfg = SimpleNamespace(
        app_env="development",
        data_dir=tmp_path / "empty",
        prompts_dir=tmp_path,
        prompt_version="v2_final",
        sop_top_k=5,
        max_recent_messages=4,
    )
    cfg.model_copy = lambda **kwargs: cfg
    monkeypatch.setattr(run_eval, "get_settings", lambda: cfg)
    monkeypatch.setattr(run_eval, "_read_json_and_sha256", lambda path: ([], "digest"))
    monkeypatch.setattr(run_eval, "_validate_cases", lambda *args: [])
    monkeypatch.setattr(run_eval, "_validate_manifest_semantics", lambda **kwargs: None)
    monkeypatch.setattr(run_eval, "_snapshot_prompts", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        run_eval, "create_embedding_client", lambda cfg: SimpleNamespace(mode="mock")
    )
    monkeypatch.setattr(
        run_eval,
        "create_repository",
        lambda *args: SimpleNamespace(
            backend_name="mock", is_empty=lambda: False, matches_data_manifest=lambda **kwargs: True
        ),
    )
    monkeypatch.setattr(run_eval, "create_llm_client", lambda cfg: SimpleNamespace(mode="mock"))
    monkeypatch.setattr(run_eval, "AuditStore", lambda *args: None)
    monkeypatch.setattr(run_eval, "ReadonlyToolService", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_eval, "eval_multiturn_20", lambda **kwargs: {"both_retained_count": 0})
    monkeypatch.setattr(
        run_eval,
        "eval_sop_retrieval_50",
        lambda **kwargs: {"hybrid_hits": 0, "vector_only_hits": 0, "hybrid_hit_rate_pct": 0},
    )
    monkeypatch.setattr(
        run_eval, "eval_tool_selection_80", lambda **kwargs: {"iterations": {"v2_final": {}}}
    )
    monkeypatch.setattr(run_eval, "eval_adversarial_20", lambda **kwargs: {"overall_pass_count": 0})
    monkeypatch.setattr(
        run_eval, "render_markdown_report", lambda metrics: "ordinary synthetic report"
    )
    return tmp_path / "output"


def test_report_render_failure_never_leaves_only_metrics(monkeypatch, inert_replay):
    def fail(metrics):
        raise ValueError("synthetic rendering failure")

    monkeypatch.setattr(run_eval, "render_markdown_report", fail)
    with pytest.raises(ValueError, match="synthetic rendering failure"):
        run_eval.run_all_evaluations(inert_replay)
    assert not (inert_replay / "metrics.json").exists()
    assert not (inert_replay / "eval_report.md").exists()


def test_second_report_write_failure_never_leaves_only_metrics(monkeypatch, inert_replay):
    original = run_eval._atomic_write_text

    def fail_second(path, value):
        if path.name == "eval_report.md":
            raise OSError("synthetic write failure")
        return original(path, value)

    monkeypatch.setattr(run_eval, "_atomic_write_text", fail_second)
    with pytest.raises(OSError, match="synthetic write failure"):
        run_eval.run_all_evaluations(inert_replay)
    assert not (inert_replay / "metrics.json").exists()
    assert not (inert_replay / "eval_report.md").exists()


def test_report_existing_directory_with_other_file_is_preserved(inert_replay):
    inert_replay.mkdir()
    existing = inert_replay / "note.txt"
    existing.write_text("keep")
    run_eval.run_all_evaluations(inert_replay)
    assert existing.read_text() == "keep"
    assert (inert_replay / "metrics.json").is_file()
    assert (inert_replay / "eval_report.md").is_file()
    with pytest.raises(FileExistsError):
        run_eval.run_all_evaluations(inert_replay)


def test_report_publish_collision_preserves_existing_file(monkeypatch, tmp_path):
    import os

    original_link = os.link

    def collision(source, destination):
        if destination.name == "eval_report.md":
            destination.write_text("other completed report")
        return original_link(source, destination)

    monkeypatch.setattr(os, "link", collision)
    with pytest.raises(FileExistsError):
        run_eval._publish_report_files(tmp_path, {"sample": "value"}, "sample")
    assert not (tmp_path / "metrics.json").exists()
    assert (tmp_path / "eval_report.md").read_text() == "other completed report"
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("fail", [False, True])
def test_replay_restores_previous_resource_path(monkeypatch, inert_replay, tmp_path, fail):
    from petro_alarm_agent.agent import tool_calls as module

    original = tmp_path / "previous-resource.json"
    monkeypatch.setattr(module, "_SCHEMA_PATH", original)
    if fail:
        def simulated_failure(**kwargs):
            raise ValueError("synthetic lifecycle failure")
        monkeypatch.setattr(run_eval, "eval_multiturn_20", simulated_failure)
        with pytest.raises(ValueError, match="synthetic lifecycle failure"):
            run_eval.run_all_evaluations(inert_replay)
    else:
        run_eval.run_all_evaluations(inert_replay)
    assert original == module._SCHEMA_PATH

