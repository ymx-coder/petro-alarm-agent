"""两种数据库共用的规程向量生命周期与无泄漏语料格式。"""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock
from typing import Any

import numpy as np

from petro_alarm_agent.adapters.embeddings import EmbeddingClient, OfflineLSAEmbeddingClient
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import SOPDocument


def sop_text(doc: SOPDocument) -> str:
    """仅对规程标题、章节和正文做语义向量化，不拼入故障码与人工关键词，杜绝纯向量评测泄漏。"""
    return " ".join((doc.title, doc.section, doc.content))


def _validate_stored_vectors(
    docs: list[SOPDocument], raw_vectors: list[Any]
) -> np.ndarray:
    """全量校验所有已存储文档向量的维度一致性与有限数值，拒绝 NaN/Inf 或残缺向量。"""
    if not raw_vectors:
        raise StorageError("规程索引缺少已存储的向量数据，请重建索引。")
    # 兼容外部自定义回调仅传首篇一维向量的旧调用方式
    if isinstance(raw_vectors[0], (int, float)):
        vectors_list = [raw_vectors]
    else:
        vectors_list = raw_vectors
        if len(vectors_list) != len(docs):
            raise StorageError("规程文档数与存储向量数不一致，请核对知识库完整性。")

    expected_dim = len(vectors_list[0])
    if expected_dim <= 0:
        raise StorageError("规程索引包含零维非法向量，请重建索引。")

    checked: list[np.ndarray] = []
    for idx, vec in enumerate(vectors_list):
        if not isinstance(vec, (list, tuple, np.ndarray)) or len(vec) != expected_dim:
            doc_id = docs[idx].doc_id if idx < len(docs) else f"#{idx}"
            raise StorageError(
                f"规程 {doc_id} 的向量维度与索引维度 {expected_dim} 不一致，请重建索引。"
            )
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or not np.isfinite(arr).all():
            doc_id = docs[idx].doc_id if idx < len(docs) else f"#{idx}"
            raise StorageError(
                f"规程 {doc_id} 包含 NaN/Inf 非法向量数值，拒绝执行检索。"
            )
        checked.append(arr)
    return np.stack(checked, axis=0)


class SOPIndex:
    """知识库向量适配器：建库与检索保持同一编码器空间，并全量校验向量维度与有限性。"""

    def __init__(self, client: EmbeddingClient):
        self._client = client
        self._ready = False
        self._dimension: int | None = None
        self._lock = Lock()

    def embed_documents(self, documents: list[SOPDocument]) -> np.ndarray:
        texts = [sop_text(doc) for doc in documents]
        self._client.fit_corpus(texts)
        vectors = np.asarray(self._client.embed_texts(texts))
        if vectors.shape != (len(texts), self._client.dimension):
            raise StorageError("生成的规程向量数量或维度不符合编码器约定。")
        if not np.isfinite(vectors).all():
            raise StorageError("生成的规程向量包含非法 NaN/Inf 数值。")
        return vectors

    def query(
        self,
        text: str,
        load_corpus: Callable[[], tuple[list[SOPDocument], list[Any]]],
    ) -> np.ndarray | None:
        with self._lock:
            if not self._ready:
                docs, stored_raw = load_corpus()
                if not docs:
                    return None
                stored_matrix = _validate_stored_vectors(docs, stored_raw)
                expected_dim = int(stored_matrix.shape[1])
                # 旧自定义加载器可能只有首篇向量；两种内置后端始终提供全量矩阵。
                texts = [sop_text(doc) for doc in docs]
                check_texts = texts[:len(stored_matrix)]
                if isinstance(self._client, OfflineLSAEmbeddingClient):
                    self._client.fit_corpus(texts)

                def matches(client: EmbeddingClient) -> bool:
                    check = np.asarray(client.embed_texts(check_texts))
                    return (
                        check.shape == stored_matrix.shape
                        and np.isfinite(check).all()
                        and np.allclose(check, stored_matrix, atol=3e-3)
                    )

                if not matches(self._client):
                    if isinstance(self._client, OfflineLSAEmbeddingClient):
                        legacy = OfflineLSAEmbeddingClient(dimension=expected_dim, min_df=2)
                        legacy.fit_corpus(texts)
                        if matches(legacy):
                            self._client = legacy
                        else:
                            raise StorageError(
                                "规程索引与当前向量模型不一致，请核对模型配置或在新库重建索引。"
                            )
                    else:
                        raise StorageError(
                            "规程索引与当前向量模型不一致，请核对模型配置或在新库重建索引。"
                        )
                self._dimension = expected_dim
                self._ready = True
        q_vec = np.asarray(self._client.embed_query(text))
        if q_vec.shape != (self._dimension,):
            raise StorageError("查询向量维度与已存储索引不一致。")
        if not np.isfinite(q_vec).all():
            raise StorageError("查询向量包含非法 NaN/Inf 数值。")
        return q_vec
