"""Neutral synthetic boundary cases for the embedding index."""

from __future__ import annotations

import numpy as np
import pytest

from petro_alarm_agent.adapters.embeddings import EmbeddingClient, OfflineLSAEmbeddingClient
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import SOPDocument
from petro_alarm_agent.storage.sop_index import SOPIndex


def doc(doc_id):
    return SOPDocument(
        doc_id=doc_id,
        title="sample",
        section="one",
        device_type="sample",
        content=doc_id,
        citation="sample",
    )


class Constant(EmbeddingClient):
    dimension = 2

    def embed_texts(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32).reshape(-1, 2)


class Switching(OfflineLSAEmbeddingClient):
    def __init__(self):
        super().__init__(dimension=2)
        self.changed = False
        self.fail = False

    def fit_corpus(self, texts):
        self.changed = any("other" in text for text in texts)

    def embed_texts(self, texts):
        if self.fail:
            raise StorageError("synthetic failure")
        return np.asarray(
            [[0.0, 1.0] if self.changed else [1.0, 0.0] for _ in texts], dtype=np.float32
        ).reshape(-1, 2)


def test_failed_rebuild_invalidates_old_fitted_state():
    client = Switching()
    index = SOPIndex(client)

    def corpus():
        return [doc("original")], [[1.0, 0.0]]

    np.testing.assert_allclose(index.query("sample", corpus), [1.0, 0.0])
    client.fail = True
    with pytest.raises(StorageError, match="synthetic failure"):
        index.embed_documents([doc("other")])
    client.fail = False
    np.testing.assert_allclose(index.query("sample", corpus), [1.0, 0.0])


@pytest.mark.parametrize("shape", [(0, 2), (1, 0)])
def test_nonempty_corpus_rejects_empty_embedding_result(shape):
    client = Constant()
    client.embed_texts = lambda texts: np.empty(shape, dtype=np.float32)
    with pytest.raises(StorageError):
        SOPIndex(client).embed_documents([doc("sample")])


def test_query_rejects_matrix_disguised_as_vector():
    client = Constant()
    client.embed_query = lambda text: np.asarray([[1.0], [0.0]])
    with pytest.raises(StorageError):
        SOPIndex(client).query("sample", lambda: ([doc("sample")], [[1.0, 0.0]]))


class LargeConstant(EmbeddingClient):
    dimension = 2048

    def embed_texts(self, texts):
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        result[:, 0] = 1.0
        return result


def test_numpy_corpus_fingerprint_covers_middle_of_large_array():
    client = LargeConstant()
    index = SOPIndex(client)
    vector = client.embed_texts(["sample"])[0]

    def corpus():
        return [doc("sample")], [vector]

    index.query("sample", corpus)
    vector[1024] = 1.0
    with pytest.raises(StorageError, match="向量模型"):
        index.query("sample", corpus)
