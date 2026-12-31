"""Offline synthetic regression cases for staged files and text."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import fetch_public_sops
import generate_data
import run_eval


@pytest.mark.parametrize(
    "writer, payload",
    [
        (fetch_public_sops._atomic_write_json, {"sample": "你好🌱"}),
        (run_eval._atomic_write_text, "你好🌱"),
    ],
)
def test_atomic_overwrite_interrupt_cleans_staging(monkeypatch, tmp_path, writer, payload):
    target = tmp_path / "sample.txt"
    target.write_text("previous", encoding="utf-8")

    def interrupted(*args):
        raise KeyboardInterrupt()

    monkeypatch.setattr("os.replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        writer(target, payload)
    assert target.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [target]


def test_manifest_without_corpus_does_not_generate_unrelated_files(monkeypatch, tmp_path):
    source = tmp_path / "public_sops_sources.json"
    source.write_text(json.dumps({"sops_sha256": "previous-hash"}), encoding="utf-8")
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
    monkeypatch.setattr(generate_data, "create_embedding_client", Mock(return_value=Mock()))
    repository = Mock()
    monkeypatch.setattr(generate_data, "OfflineSQLiteRepository", repository)
    with pytest.raises(ValueError, match="来源清单"):
        generate_data.generate_all(tmp_path)
    assert list(tmp_path.iterdir()) == [source]
    repository.assert_not_called()


def test_complete_sentence_keeps_combined_punctuation():
    assert fetch_public_sops._trim_to_sentences("测试文本？！", 20) == "测试文本？！"


def test_excerpt_uses_complete_alternative_when_best_paragraph_is_incomplete():
    lead = "这是一个用于核对普通文本处理的完整示例。其余内容用于构成自然段，是一个完整句子。"
    incomplete = "重点词" * 20
    extract = lead + "\n\n" + incomplete
    result = fetch_public_sops._select_best_excerpt(extract, ("重点词",), max_chars=100)
    assert result == lead


def test_excerpt_accepts_crlf_paragraph_boundaries():
    lead = "普通说明文字" * 7 + "。"
    best = "重点词示例句子" * 6 + "。"
    lf = fetch_public_sops._select_best_excerpt(lead + "\n\n" + best, ("重点词",), max_chars=60)
    crlf = fetch_public_sops._select_best_excerpt(
        lead + "\r\n\r\n" + best, ("重点词",), max_chars=60
    )
    assert lf == best
    assert crlf == lf
