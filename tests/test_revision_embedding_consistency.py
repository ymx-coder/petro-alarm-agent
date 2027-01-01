"""Ordinary storage and embedding consistency regressions with synthetic records."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from petro_alarm_agent.adapters.embeddings import (
    EmbeddingClient,
    OfflineLSAEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
)
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import SOPDocument
from petro_alarm_agent.storage.sop_index import SOPIndex


def document(name):
    return SOPDocument(
        doc_id=name,
        title="sample",
        section="one",
        device_type="sample",
        content=name,
        citation="sample",
    )


class Constant(EmbeddingClient):
    dimension = 2

    def embed_texts(self, texts):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


@pytest.mark.parametrize(
    "docs,stored,include",
    [
        ([], [[1.0, 0.0]], None),
        ([document("a")], [], lambda _: False),
        ([document("a"), document("b")], [[1.0, 0.0]], lambda d: d.doc_id == "b"),
    ],
)
def test_misaligned_corpus_cannot_look_empty(docs, stored, include):
    with pytest.raises(StorageError, match="规程文档数"):
        SOPIndex(Constant()).query("sample", lambda: (docs, stored), include=include)


@pytest.mark.parametrize("stored", [[None], [["not numeric", 0]], [[object(), 0]]])
def test_invalid_stored_vector_uses_repository_exception(stored):
    with pytest.raises(StorageError):
        SOPIndex(Constant()).query("sample", lambda: ([document("a")], stored))


def test_invalid_query_vector_uses_repository_exception():
    client = Constant()
    client.embed_query = lambda _: ["not numeric", 0]
    with pytest.raises(StorageError):
        SOPIndex(client).query("sample", lambda: ([document("a")], [[1.0, 0.0]]))


def test_mixed_remote_batches_are_recomputed_in_one_space(monkeypatch):
    client = OpenAICompatibleEmbeddingClient(
        base_url="http://example.invalid", api_key="", model="fixture", dimension=2
    )
    calls = []
    text = [str(i) for i in range(65)]

    def batch(items):
        calls.append(items)
        if len(calls) == 2:
            client.mode = "offline_lsa_fallback"
            return np.tile([[0.0, 1.0]], (len(items), 1))
        client.mode = "openai_compatible"
        return np.tile([[1.0, 0.0]], (len(items), 1))

    monkeypatch.setattr(client, "_embed_batch", batch)
    monkeypatch.setattr(
        client._fallback, "embed_texts", lambda items: np.tile([[0.0, 1.0]], (len(items), 1))
    )
    result = client.embed_texts(text)
    np.testing.assert_array_equal(result, np.tile([[0.0, 1.0]], (65, 1)))
    assert client.mode == "offline_lsa_fallback"


class PausingLSA(OfflineLSAEmbeddingClient):
    def __init__(self):
        super().__init__(dimension=2)
        self.enter_query = Event()
        self.release_query = Event()
        self.fitted = Event()
        self.other = False

    def fit_corpus(self, texts):
        self.other = any("other" in text for text in texts)
        if self.other:
            self.fitted.set()

    def embed_texts(self, texts):
        return np.tile([[0.0, 1.0] if self.other else [1.0, 0.0]], (len(texts), 1))

    def embed_query(self, text):
        self.enter_query.set()
        assert self.release_query.wait(5)
        return self.embed_texts([text])[0]


def test_rebuild_does_not_change_offline_query_space():
    client = PausingLSA()
    idx = SOPIndex(client)
    started = Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        q = pool.submit(idx.query, "sample", lambda: ([document("first")], [[1.0, 0.0]]))
        try:
            assert client.enter_query.wait(5)

            def rebuild():
                started.set()
                return idx.embed_documents([document("other")])

            other = pool.submit(rebuild)
            assert started.wait(5)
            # Rebuild must not refit while this query uses the old corpus.
            refit_during_query = client.fitted.wait(0.3)
        finally:
            client.release_query.set()
        result = q.result(timeout=5)
        other.result(timeout=5)
    assert not refit_during_query
    np.testing.assert_array_equal(result, [1.0, 0.0])


def test_zero_direction_remote_response_rejected():
    client = OpenAICompatibleEmbeddingClient(
        base_url="http://example.invalid", api_key="", model="fixture", dimension=2, strict=True
    )
    with pytest.raises(StorageError):
        client._parse_response_vectors({"data": [{"index": 0, "embedding": [0.0, 0.0]}]}, 1)


def test_remote_success_batches_preserve_order(monkeypatch):
    client = OpenAICompatibleEmbeddingClient(
        base_url="http://example.invalid", api_key="", model="fixture", dimension=2, strict=True
    )
    calls = []

    def batch(items):
        calls.append(len(items))
        client.mode = "openai_compatible"
        return np.asarray([[int(x), 1.0] for x in items], dtype=np.float32)

    monkeypatch.setattr(client, "_embed_batch", batch)
    result = client.embed_texts([str(i) for i in range(65)])
    np.testing.assert_array_equal(result[:, 0], np.arange(65))
    assert calls == [32, 32, 1]
    assert client.mode == "openai_compatible"


def test_valid_online_remote_queries_can_overlap(monkeypatch):
    client = OpenAICompatibleEmbeddingClient(
        base_url="http://example.invalid", api_key="", model="fixture", dimension=2, strict=True
    )
    index = SOPIndex(client)
    monkeypatch.setattr(client, "embed_texts", lambda items: np.tile([[1.0, 0.0]], (len(items), 1)))
    first_entered, second_entered, release = Event(), Event(), Event()

    def embed(query):
        (first_entered if query == "first" else second_entered).set()
        assert release.wait(5)
        return np.array([1.0, 0.0])

    monkeypatch.setattr(client, "embed_query", embed)
    docs = [document("a")]

    def corpus():
        return docs, [[1.0, 0.0]]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(index.query, "first", corpus)
        try:
            assert first_entered.wait(5)
            second = pool.submit(index.query, "second", corpus)
            overlapped = second_entered.wait(2)
        finally:
            release.set()
        np.testing.assert_allclose(first.result(timeout=5), [1.0, 0.0])
        np.testing.assert_allclose(second.result(timeout=5), [1.0, 0.0])
    assert overlapped
