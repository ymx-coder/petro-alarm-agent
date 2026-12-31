"""两种数据库共用的规程向量生命周期与无泄漏语料格式。"""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock

import numpy as np

from petro_alarm_agent.adapters.embeddings import EmbeddingClient, OfflineLSAEmbeddingClient
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import SOPDocument


def sop_text(doc: SOPDocument) -> str:
    """仅对规程标题、章节和正文做语义向量化，不拼入故障码与人工关键词，杜绝纯向量评测泄漏。"""
    return " ".join((doc.title, doc.section, doc.content))


class SOPIndex:
    """知识库向量适配器：建库与检索保持同一编码器空间，并校验向量维度与一致性。"""

    def __init__(self, client: EmbeddingClient):
        self._client = client
        self._ready = False
        self._lock = Lock()

    def embed_documents(self, documents: list[SOPDocument]) -> np.ndarray:
        texts = [sop_text(doc) for doc in documents]
        self._client.fit_corpus(texts)
        return self._client.embed_texts(texts)

    def query(
        self,
        text: str,
        load_corpus: Callable[[], tuple[list[SOPDocument], list[float]]],
    ) -> np.ndarray | None:
        with self._lock:
            if not self._ready:
                docs, sample = load_corpus()
                if not docs:
                    return None
                if isinstance(self._client, OfflineLSAEmbeddingClient):
                    self._client.fit_corpus([sop_text(doc) for doc in docs])
                # 仅以文档编码（不加 query instruction）核对向量空间一致性
                check = self._client.embed_texts([sop_text(docs[0])])[0]
                if (
                    check.size == len(sample)
                    and isinstance(self._client, OfflineLSAEmbeddingClient)
                    and not np.allclose(check, sample, atol=2e-3)
                ):
                    legacy = OfflineLSAEmbeddingClient(dimension=len(sample), min_df=2)
                    legacy.fit_corpus([sop_text(doc) for doc in docs])
                    check = legacy.embed_texts([sop_text(docs[0])])[0]
                    if np.allclose(check, sample, atol=2e-3):
                        self._client = legacy
                if check.size != len(sample) or not np.allclose(check, sample, atol=3e-3):
                    raise StorageError(
                        "规程索引与当前向量模型不一致，请核对模型配置或在新库重建索引。"
                    )
                self._ready = True
        return self._client.embed_query(text)
