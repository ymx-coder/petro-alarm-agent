"""Deterministic ordinary data-contract matrix; no live services or model claims."""

from types import SimpleNamespace

import numpy as np
import pytest

from petro_alarm_agent.adapters.embeddings import EmbeddingClient, OpenAICompatibleEmbeddingClient
from petro_alarm_agent.evaluation.ranking import eval_sop_retrieval_50
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import SOPDocument
from petro_alarm_agent.storage.sop_index import SOPIndex


class UnitEmbedding(EmbeddingClient):
    dimension = 2

    def embed_texts(self, texts):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


def make_doc(i):
    return SOPDocument(
        doc_id=f"doc-{i}",
        title="sample",
        section="one",
        device_type="sample",
        content=f"record {i}",
        citation="source",
    )


@pytest.mark.parametrize("seed", range(250))
def test_ordinary_snapshot_matrix(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 17))
    docs = [make_doc(i) for i in range(n)]
    stored = [[1.0, 0.0] for _ in docs]
    chosen = {docs[i].doc_id for i in range(n) if rng.integers(0, 2)}
    result = SOPIndex(UnitEmbedding()).query_snapshot(
        "sample", lambda: (docs, stored), include=lambda doc: doc.doc_id in chosen
    )
    if not chosen:
        assert result is None
    else:
        vector, actual_docs, actual_stored = result
        np.testing.assert_allclose(vector, [1.0, 0.0])
        assert actual_docs == docs and actual_stored == stored


@pytest.mark.parametrize("seed", range(250))
def test_ordinary_alignment_matrix(seed):
    rng = np.random.default_rng(seed + 250)
    n = int(rng.integers(0, 16))
    m = n + int(rng.integers(1, 5))
    if n and rng.integers(0, 2):
        m = max(0, n - int(rng.integers(1, 5)))
    docs = [make_doc(i) for i in range(n)]
    stored = [[1.0, 0.0] for _ in range(m)]
    chosen = {d.doc_id for d in docs if rng.integers(0, 2)}
    with pytest.raises(StorageError, match="规程文档数"):
        SOPIndex(UnitEmbedding()).query(
            "sample", lambda: (docs, stored), include=lambda d: d.doc_id in chosen
        )


@pytest.mark.parametrize("seed", range(250))
def test_ordered_vector_matrix(seed):
    rng = np.random.default_rng(seed + 500)
    n = int(rng.integers(1, 17))
    arr = rng.random((n, 3)) + 0.01
    client = OpenAICompatibleEmbeddingClient(
        base_url="http://example.invalid", api_key="", model="fixture", dimension=3, strict=True
    )
    rows = [{"index": int(i), "embedding": arr[i].tolist()} for i in rng.permutation(n)]
    got = client._parse_response_vectors({"data": rows}, n)
    want = arr / np.linalg.norm(arr, axis=1, keepdims=True)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("seed", range(250))
def test_metric_ranking_matrix(seed):
    rng = np.random.default_rng(seed + 750)
    k = int(rng.integers(1, 21))
    size = int(rng.integers(0, k + 1))
    ids = [f"doc-{i}" for i in range(size)]
    target = f"doc-{int(rng.integers(0, k + 2))}"

    class Repo:
        def search_sops(self, query, **kwargs):
            return [SimpleNamespace(doc_id=x) for x in ids]

    report = eval_sop_retrieval_50(
        repo=Repo(),
        queries_data=[
            {"query_id": "q1", "query": "sample", "query_type": "fixture", "target_doc_id": target}
        ],
        top_k=k,
    )
    rank = ids.index(target) + 1 if target in ids else None
    assert report["hybrid_hits"] == int(rank is not None)
    assert report["ranking"]["hybrid_rank"]["top1_hits"] == int(rank == 1)
    assert report["ranking"]["hybrid_rank"]["mrr_at_k"] == (round(1 / rank, 4) if rank else 0)
