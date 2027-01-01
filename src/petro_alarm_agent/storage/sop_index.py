"""两种数据库共用的规程向量生命周期与无泄漏语料格式。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from threading import Lock
from typing import Any

import numpy as np

from petro_alarm_agent.adapters.embeddings import (
    EmbeddingClient,
    OfflineLSAEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
)
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import SOPDocument


def sop_text(doc: SOPDocument) -> str:
    """仅对规程标题、章节和正文做语义向量化，不拼入故障码与人工关键词，杜绝纯向量评测泄漏。"""
    return " ".join((doc.title, doc.section, doc.content))


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """逐行 L2 归一化（56）；零向量无法定义余弦方向，直接拒绝而非静默参与点积。"""
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or bool((norms <= 1e-12).any()):
        raise StorageError("规程向量包含 NaN/Inf 或零向量，请重建索引。")
    return (matrix / norms).astype(np.float32)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    try:
        arr = np.asarray(vector, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StorageError("查询向量无法转换为浮点数组。") from exc
    if arr.ndim != 1:
        raise StorageError("查询向量必须是一维数组。")
    return _normalize_rows(arr.reshape(1, -1))[0]


def _validate_stored_vectors(
    docs: list[SOPDocument], raw_vectors: list[Any]
) -> np.ndarray:
    """校验给定文档集的存储向量并返回归一化矩阵（56/69：只验调用方过滤后的集合）。"""
    if len(raw_vectors) == 0:
        raise StorageError("规程索引缺少已存储的向量数据，请重建索引。")
    # A legacy one-document callback may supply a flat numeric vector.
    if isinstance(raw_vectors[0], (int, float, np.number)):
        vectors_list = [raw_vectors]
    else:
        vectors_list = raw_vectors
    if len(vectors_list) != len(docs):
        raise StorageError("规程文档数与存储向量数不一致，请核对知识库完整性。")

    expected_dim: int | None = None
    checked: list[np.ndarray] = []
    for idx, vec in enumerate(vectors_list):
        doc_id = docs[idx].doc_id
        if not isinstance(vec, (list, tuple, np.ndarray)):
            raise StorageError(f"规程 {doc_id} 缺少合法向量数组，请重建索引。")
        try:
            arr = np.asarray(vec, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise StorageError(f"规程 {doc_id} 向量无法转换为浮点数组。") from exc
        if arr.ndim != 1 or arr.size == 0:
            raise StorageError(f"规程 {doc_id} 的向量形状非法，请重建索引。")
        if not np.isfinite(arr).all():
            raise StorageError(f"规程 {doc_id} 包含 NaN/Inf 非法向量数值，拒绝执行检索。")
        if expected_dim is None:
            expected_dim = arr.size
        if arr.size != expected_dim:
            raise StorageError(
                f"规程 {doc_id} 的向量维度与索引维度 {expected_dim} 不一致，请重建索引。"
            )
        if float(np.linalg.norm(arr.astype(np.float64))) <= 1e-12:
            raise StorageError(f"规程 {doc_id} 是零向量，无法计算余弦相似度，请重建索引。")
        checked.append(arr)
    return _normalize_rows(np.stack(checked, axis=0))


def _corpus_fingerprint(docs: list[SOPDocument], raw_vectors: list[Any]) -> str:
    """语料指纹（55）：文档身份/文本/类型/故障码与存储向量任一变化都使缓存失效。"""
    digest = hashlib.sha256()
    for doc in docs:
        digest.update(doc.doc_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sop_text(doc).encode("utf-8"))
        digest.update(b"\0")
        digest.update(doc.device_type.encode("utf-8"))
        digest.update(b"\0")
        digest.update(",".join(sorted(doc.fault_codes)).encode("utf-8"))
        digest.update(b"\n")
    try:
        arr = np.asarray(raw_vectors, dtype=np.float32)
        digest.update(str(arr.shape).encode())
        digest.update(arr.tobytes())
    except (TypeError, ValueError):
        digest.update(json.dumps(raw_vectors, default=str).encode("utf-8"))
    return digest.hexdigest()


class SOPIndex:
    """知识库向量适配器：建库与检索保持同一编码器空间，语料指纹变化即重新校验（55）。"""

    def __init__(self, client: EmbeddingClient):
        self._client = client
        self._fingerprint: str | None = None
        self._validated_selection: tuple[str, ...] | None = None
        self._validated_mode: str | None = None
        self._lock = Lock()

    def embed_documents(self, documents: list[SOPDocument]) -> np.ndarray:
        texts = [sop_text(doc) for doc in documents]
        with self._lock:
            # 拟合可能修改编码器状态，即使随后报错也不能复用旧验证结论。
            self._fingerprint = None
            self._validated_selection = None
            self._validated_mode = None
            self._client.fit_corpus(texts)
            vectors = np.asarray(self._client.embed_texts(texts), dtype=np.float32)
            if not documents and vectors.size == 0:
                return vectors.reshape(0, 0)
            if vectors.ndim != 2 or vectors.shape[0] != len(documents) or vectors.shape[1] == 0:
                raise StorageError("生成的规程向量形状与文档数不一致。")
            return _normalize_rows(vectors)

    def verify_stored_embeddings(
        self, docs: list[SOPDocument], raw_vectors: list[Any]
    ) -> bool:
        """核对存储 embedding 的维度、单位范数与当前编码器指纹（58）。

        清单比对不能只看文本：向量被换成同维度随机数、旧模型向量或未归一化
        向量时，文本清单仍相等但检索空间已经变了，必须判不一致。
        """
        if len(docs) != len(raw_vectors):
            return False
        if not docs:
            return True
        try:
            stored = _validate_stored_vectors(docs, raw_vectors)
            raw = np.asarray(raw_vectors, dtype=np.float64)
            norms = np.linalg.norm(raw, axis=1)
            if not bool(((norms > 0.99) & (norms < 1.01)).all()):
                return False
            expected = self.embed_documents(sorted(docs, key=lambda d: d.doc_id))
        except (StorageError, ValueError, TypeError):
            return False
        # embed_documents 按 doc_id 排序重算；存储侧同样按 doc_id 对齐后逐行比对。
        order = sorted(range(len(docs)), key=lambda i: docs[i].doc_id)
        if expected.shape != stored.shape:
            return False
        return bool(np.allclose(stored[order], expected, atol=3e-3))

    def query_snapshot(
        self,
        text: str,
        load_corpus: Callable[[], tuple[list[SOPDocument], list[Any]]],
        *,
        include: Callable[[SOPDocument], bool] | None = None,
    ) -> tuple[np.ndarray, list[SOPDocument], list[Any]] | None:
        result = self._query_inner(text, load_corpus, include=include)
        return result

    def query(
        self,
        text: str,
        load_corpus: Callable[[], tuple[list[SOPDocument], list[Any]]],
        *,
        include: Callable[[SOPDocument], bool] | None = None,
    ) -> np.ndarray | None:
        result = self._query_inner(text, load_corpus, include=include)
        return result[0] if result else None

    def _query_inner(
        self,
        text: str,
        load_corpus: Callable[[], tuple[list[SOPDocument], list[Any]]],
        *,
        include: Callable[[SOPDocument], bool] | None = None,
    ) -> tuple[np.ndarray, list[SOPDocument], list[Any]] | None:
        """返回归一化查询向量。

        每次都重新加载语料并比对指纹（55），不再首查后永不失效；向量完整性
        只校验 include 过滤后的集合（69），过滤外规程的坏向量不阻断本次检索。
        离线 LSA 仍按全量语料拟合，因为存储向量就是在全量语料上生成的。
        """
        docs, stored_raw = load_corpus()
        with self._lock:
            if len(stored_raw) != len(docs):
                raise StorageError("规程文档数与存储向量数不一致，请核对知识库完整性。")
            if not docs:
                self._fingerprint = None
                self._validated_selection = None
                self._validated_mode = None
                return None
            selected = [
                (doc, vec)
                for doc, vec in zip(docs, stored_raw, strict=True)
                if include is None or include(doc)
            ]
            if include is not None and not selected:
                return None
            # 过滤集向量每次都校验（69）：泵类通过不能替机器人类的坏向量背书；
            # 拟合/空间核对只在语料指纹变化时重做（55），不重复 fit。
            stored_matrix = _validate_stored_vectors(
                [doc for doc, _ in selected], [vec for _, vec in selected]
            )
            selected_docs = [doc for doc, _ in selected]
            fingerprint = _corpus_fingerprint(docs, stored_raw)
            selection = tuple(doc.doc_id for doc in selected_docs)
            expected_dim = int(stored_matrix.shape[1])
            if fingerprint != self._fingerprint:
                if isinstance(self._client, OfflineLSAEmbeddingClient):
                    self._client.fit_corpus([sop_text(doc) for doc in docs])
                self._fingerprint = fingerprint
                self._validated_selection = None
                self._validated_mode = None

            if selection != self._validated_selection or getattr(self._client, "mode", None) != self._validated_mode:
                self._validated_selection = None
                self._validated_mode = None
                # 仅以文档编码（不加 query instruction）核对向量空间一致性
                selected_texts = [sop_text(doc) for doc in selected_docs]
                raw_check = np.asarray(self._client.embed_texts(selected_texts), dtype=np.float32)
                if raw_check.shape != stored_matrix.shape:
                    raise StorageError("规程索引与当前向量模型不一致，请核对模型配置。")
                check = _normalize_rows(raw_check)
                if (
                    check.shape == stored_matrix.shape
                    and isinstance(self._client, OfflineLSAEmbeddingClient)
                    and not np.allclose(check, stored_matrix, atol=2e-3)
                ):
                    legacy = OfflineLSAEmbeddingClient(dimension=expected_dim, min_df=2)
                    legacy.fit_corpus([sop_text(doc) for doc in docs])
                    legacy_check = _normalize_rows(legacy.embed_texts(selected_texts))
                    if np.allclose(legacy_check, stored_matrix, atol=2e-3):
                        self._client = legacy
                        check = legacy_check

                if check.shape != stored_matrix.shape or not np.allclose(check, stored_matrix, atol=3e-3):
                    raise StorageError(
                        "规程索引与当前向量模型不一致，请核对模型配置或在新库重建索引。"
                    )
                self._validated_selection = selection
                self._validated_mode = getattr(self._client, "mode", None)
            validated_mode = self._validated_mode
            snapshot = (docs, stored_raw)
            client = self._client
            # Corpus-fitted encoders must not be refitted between validation
            # and query encoding. Online remote calls can remain concurrent:
            # they use the remote encoder, and a fallback result is rejected.
            parallel_remote = (
                isinstance(client, OpenAICompatibleEmbeddingClient)
                and validated_mode == "openai_compatible"
            )
            if not parallel_remote:
                raw_query = client.embed_query(text)
                if getattr(client, "mode", None) != validated_mode:
                    self._validated_selection = None
                    self._validated_mode = None
                    raise StorageError("查询向量编码模式与已校验索引不一致，请重新查询。")
        if parallel_remote:
            raw_query = client.embed_query(text)
            if getattr(client, "mode", None) != validated_mode:
                with self._lock:
                    if (
                        self._client is client and self._fingerprint == fingerprint
                        and self._validated_selection == selection
                    ):
                        self._validated_selection = None
                        self._validated_mode = None
                raise StorageError("查询向量编码模式与已校验索引不一致，请重新查询。")
        q_vec = _normalize_vector(raw_query)
        if q_vec.size != expected_dim:
            raise StorageError("查询向量维度与存储索引不一致。")
        return q_vec, snapshot[0], snapshot[1]
