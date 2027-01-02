"""Synthetic file and provenance lifecycle regressions; no external calls."""

from __future__ import annotations

import contextlib
import hashlib
import os
from types import SimpleNamespace

import pytest

import fetch_public_sops
import generate_data
import run_eval
from fixtures.manifest import canonical_json_sha256, validate_source_manifest


def documents():
    return [
        {"doc_id": "A", "content": "First complete statement."},
        {"doc_id": "B", "content": "Second complete statement."},
    ]


def source_manifest(docs):
    return {
        "documents_count": len(docs),
        "unique_articles_count": len(docs),
        "sources": [
            {
                "doc_id": d["doc_id"],
                "url": f"https://example.invalid/{d['doc_id']}",
                "content_sha256": hashlib.sha256(d["content"].encode()).hexdigest(),
            }
            for d in docs
        ],
    }


@pytest.mark.parametrize(
    "kind",
    ["altered_content", "wrong_count", "duplicate", "missing", "wrong_article_count", "bad_hash"],
)
def test_source_manifest_checks_ordinary_record_consistency(kind):
    rows = documents()
    manifest = source_manifest(rows)
    if kind == "altered_content":
        rows[0]["content"] = "Changed statement."
    elif kind == "wrong_count":
        manifest["documents_count"] = 3
    elif kind == "duplicate":
        manifest["sources"][1] = dict(manifest["sources"][0])
    elif kind == "missing":
        manifest["sources"].pop()
    elif kind == "wrong_article_count":
        manifest["unique_articles_count"] = 1
    elif kind == "bad_hash":
        manifest["sources"][0]["content_sha256"] = "not-a-digest"
    with pytest.raises(ValueError):
        validate_source_manifest(manifest, rows)


@pytest.mark.parametrize(
    "raw", ['{"sample": 1, "sample": 2}', '{"sample": NaN}', '{"sample": 1e999}']
)
def test_replay_input_does_not_silently_accept_ambiguous_json(tmp_path, raw):
    path = tmp_path / "input.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        run_eval._read_json_and_sha256(path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_semantic_hash_rejects_non_json_numbers(value):
    with pytest.raises(ValueError):
        canonical_json_sha256({"value": value})


def test_existing_invalid_utf8_is_preserved_as_conflict(tmp_path):
    p = tmp_path / "fixture.json"
    p.write_bytes(b"\xff")
    with pytest.raises(FileExistsError):
        generate_data._write_json_no_overwrite(p, {"sample": True})
    assert p.read_bytes() == b"\xff"
    assert list(tmp_path.iterdir()) == [p]


def fake_fixtures(monkeypatch):
    monkeypatch.setattr(generate_data, "get_settings", lambda: SimpleNamespace())
    for name in (
        "build_devices",
        "build_alarms",
        "build_sops",
        "build_sop_eval_50",
        "build_multiturn_20",
        "build_tool_regression_80",
        "build_adversarial_20",
    ):
        monkeypatch.setattr(generate_data, name, lambda: [])


@pytest.mark.parametrize("raw", [b"\xff", b'{"broken":', b'{"sample":1,"sample":1}'])
def test_preflight_preserves_invalid_json_and_no_partial_fixtures(monkeypatch, tmp_path, raw):
    fake_fixtures(monkeypatch)
    existing = tmp_path / "alarms.json"
    existing.write_bytes(raw)
    with pytest.raises(FileExistsError):
        generate_data.generate_all(tmp_path)
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == raw


def test_batch_publish_failure_rolls_back_only_new_fixture_files(monkeypatch, tmp_path):
    fake_fixtures(monkeypatch)
    existing = tmp_path / "devices.json"
    existing.write_text("[]", encoding="utf8")
    unrelated = tmp_path / "note.txt"
    unrelated.write_text("keep", encoding="utf8")
    original = os.link

    def fail_later(source, destination):
        if destination.parent == tmp_path and destination.name == "sops.json":
            raise OSError("synthetic output failure")
        return original(source, destination)

    monkeypatch.setattr(os, "link", fail_later)
    with pytest.raises(OSError, match="synthetic output failure"):
        generate_data.generate_all(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"devices.json", "note.txt"}
    assert existing.read_text() == "[]" and unrelated.read_text() == "keep"


def test_report_collision_does_not_delete_other_completed_replacement(monkeypatch, tmp_path):
    original = os.link

    def another_writer(source, destination):
        if destination.name == "eval_report.md":
            replacement = tmp_path / "replacement"
            replacement.write_text("independent completed report", encoding="utf8")
            os.replace(replacement, tmp_path / "metrics.json")
            raise FileExistsError("ordinary output collision")
        return original(source, destination)

    monkeypatch.setattr(os, "link", another_writer)
    with pytest.raises(FileExistsError):
        run_eval._publish_report_files(tmp_path, {"sample": 1}, "sample")
    assert (tmp_path / "metrics.json").read_text() == "independent completed report"


@pytest.mark.parametrize("had_previous", [False, True])
def test_public_corpus_is_not_published_before_manifest_staged(monkeypatch, tmp_path, had_previous):
    old = b'[{"doc_id":"previous"}]'
    corpus = tmp_path / "sops.json"
    if had_previous:
        corpus.write_bytes(old)
    monkeypatch.setattr(fetch_public_sops, "PUBLIC_SOP_MAPPING", [])
    monkeypatch.setattr(fetch_public_sops, "_fetch_wiki_batch", lambda titles: {})
    rows = documents()
    monkeypatch.setattr(
        fetch_public_sops,
        "_build_sops_and_sources",
        lambda fetched: (rows, source_manifest(rows)["sources"]),
    )
    original = fetch_public_sops._atomic_write_json

    def fail_manifest(path, value):
        if path.name == "public_sops_sources.json":
            assert corpus.exists() is had_previous
            if had_previous:
                assert corpus.read_bytes() == old
            raise OSError("synthetic manifest staging failure")
        return original(path, value)

    monkeypatch.setattr(fetch_public_sops, "_atomic_write_json", fail_manifest)
    with pytest.raises(OSError, match="synthetic manifest staging failure"):
        fetch_public_sops.fetch_and_build_public_sops(tmp_path)
    assert corpus.exists() is had_previous
    if had_previous:
        assert corpus.read_bytes() == old


@pytest.mark.parametrize("writer", ["fixtures", "report"])
def test_publication_interrupted_after_link_recovers_own_file(monkeypatch, tmp_path, writer):
    original = os.link

    def interrupted_after_success(source, destination):
        result = original(source, destination)
        if destination.parent == tmp_path and destination.name in {"metrics.json", "alarms.json"}:
            raise KeyboardInterrupt()
        return result

    monkeypatch.setattr(os, "link", interrupted_after_success)
    with pytest.raises(KeyboardInterrupt):
        if writer == "fixtures":
            fake_fixtures(monkeypatch)
            generate_data.generate_all(tmp_path)
        else:
            run_eval._publish_report_files(tmp_path, {"fixture": 1}, "fixture")
    assert list(tmp_path.iterdir()) == []


def test_single_fixture_interrupted_after_link_recovers_own_file(monkeypatch, tmp_path):
    path = tmp_path / "sample.json"
    original = os.link

    def interrupted_after_success(source, destination):
        original(source, destination)
        raise KeyboardInterrupt()

    monkeypatch.setattr(os, "link", interrupted_after_success)
    with pytest.raises(KeyboardInterrupt):
        generate_data._write_json_no_overwrite(path, {"sample": 1})
    assert list(tmp_path.iterdir()) == []


def test_public_corpus_second_replace_interrupt_restores_both_files(monkeypatch, tmp_path):
    before_sops = b'[{"doc_id":"old"}]'
    before_manifest = b'{"documents_count":1,"note":"old"}'
    corpus, manifest = tmp_path / "sops.json", tmp_path / "public_sops_sources.json"
    corpus.write_bytes(before_sops)
    manifest.write_bytes(before_manifest)
    monkeypatch.setattr(fetch_public_sops, "PUBLIC_SOP_MAPPING", [])
    monkeypatch.setattr(fetch_public_sops, "_fetch_wiki_batch", lambda titles: {})
    rows = documents()
    monkeypatch.setattr(
        fetch_public_sops,
        "_build_sops_and_sources",
        lambda fetched: (rows, source_manifest(rows)["sources"]),
    )
    original = os.replace
    fired = False

    def interrupt_after_replace(source, destination):
        nonlocal fired
        original(source, destination)
        if destination == manifest and not fired:
            fired = True
            raise KeyboardInterrupt()

    monkeypatch.setattr(os, "replace", interrupt_after_replace)
    with pytest.raises(KeyboardInterrupt):
        fetch_public_sops.fetch_and_build_public_sops(tmp_path)
    assert corpus.read_bytes() == before_sops
    assert manifest.read_bytes() == before_manifest
    assert {p.name for p in tmp_path.iterdir()} == {"sops.json", "public_sops_sources.json"}


@pytest.mark.parametrize(
    "writer,payload",
    [
        (fetch_public_sops._atomic_write_json, {"sample": 1}),
        (run_eval._atomic_write_text, "sample"),
        (generate_data._write_json_no_overwrite, {"sample": 1}),
    ],
)
def test_failed_fdopen_releases_raw_descriptor(monkeypatch, tmp_path, writer, payload):
    descriptor = []

    def fail_open(fd, *args, **kwargs):
        descriptor.append(fd)
        raise OSError("synthetic descriptor setup failure")

    monkeypatch.setattr(os, "fdopen", fail_open)
    with pytest.raises(OSError):
        writer(tmp_path / "output", payload)
    assert len(descriptor) == 1
    fd = descriptor[0]
    try:
        with pytest.raises(OSError):
            os.fstat(fd)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("error", [OSError("ordinary setup failure"), KeyboardInterrupt()])
@pytest.mark.parametrize("phase", ["connect", "init"])
def test_incident_repository_closes_failed_connection(monkeypatch, tmp_path, error, phase):
    from petro_alarm_agent import incidents

    class Connection:
        def __init__(self):
            self.calls = 0
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql):
            self.calls += 1
            if phase == "connect" and self.calls == 1:
                raise error
            if phase == "init" and "journal_mode" in sql.lower():
                raise error

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(incidents.sqlite3, "connect", lambda path: connection)
    if phase == "connect":
        repository = incidents.IncidentLog.__new__(incidents.IncidentLog)
        repository.path = tmp_path / "fixture.sqlite3"
        with pytest.raises(type(error)):
            repository._connect()
    else:
        with pytest.raises(type(error)):
            incidents.IncidentLog(tmp_path / "fixture.sqlite3", object())
    assert connection.closed
