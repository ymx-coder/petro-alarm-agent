"""规程向量化：支持本地 BAAI/bge-small-zh-v1.5 语义向量、OpenAI-compatible 接口与离线 LSA 回退。"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from petro_alarm_agent.config import Settings
from petro_alarm_agent.exceptions import StorageError

logger = logging.getLogger("petro_alarm_agent.adapters.embeddings")

_BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
_DEFAULT_BGE_CANDIDATE_DIRS: tuple[Path, ...] = (
    Path("D:/workspace/models/bge-small-zh-v1.5"),
    Path("/models/bge-small-zh-v1.5"),
)


class EmbeddingClient(ABC):
    """文本向量化统一适配接口。"""

    mode: str = "offline_lsa"
    dimension: int = 128

    def fit_corpus(self, texts: list[str]) -> None:
        """可选：允许离线无监督向量器在目标知识库语料上拟合子空间。"""
        _ = texts

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """批量生成 L2 归一化浮点向量，形状为 (len(texts), dimension)。"""

    def embed_query(self, text: str) -> np.ndarray:
        """生成单条查询向量。"""
        return self.embed_texts([text])[0]


class LocalBGEEmbeddingClient(EmbeddingClient):
    """本地真实中文语义向量模型（默认 BAAI/bge-small-zh-v1.5，原生 512 维 L2 归一化）。"""

    def __init__(self, model_path: str | Path, *, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self._model_path = str(model_path)
        self._model: Any = SentenceTransformer(self._model_path, device=device, local_files_only=True)
        getter = getattr(self._model, "get_embedding_dimension", None)
        if getter is None:
            getter = self._model.get_sentence_embedding_dimension
        dim = getter()
        self.dimension = int(dim) if dim else 512
        self.mode = f"local_bge:{Path(self._model_path).name}"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([f"{_BGE_ZH_QUERY_INSTRUCTION}{text}"])[0]


class OfflineLSAEmbeddingClient(EmbeddingClient):
    """基于标准 Char-ngram TF-IDF + TruncatedSVD (LSA) 的无监督离线稠密向量器（无模型权重时的回退）。"""

    def __init__(self, dimension: int = 128, *, svd_rank: int = 24, min_df: int = 1) -> None:
        self.dimension = dimension
        self.mode = "offline_lsa"
        self._svd_rank = min(svd_rank, dimension)
        self._min_df = min_df
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    def fit_corpus(self, texts: list[str]) -> None:
        """在原始文档语料上拟合无监督 TF-IDF + 低秩 SVD 语义子空间。"""
        if len(texts) < 4:
            return
        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 3),
            sublinear_tf=True,
            min_df=self._min_df,
            max_features=8000,
        )
        tfidf = vec.fit_transform(texts)
        n_comp = min(self._svd_rank, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if n_comp < 2:
            return
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        svd.fit(tfidf)
        self._vectorizer = vec
        self._svd = svd

    def _hash_fallback(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        cleaned = text.strip().lower()
        for i in range(max(len(cleaned) - 1, 0)):
            gram = cleaned[i : i + 2]
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
            slot = int.from_bytes(digest[:2], "little") % self.dimension
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[slot] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else np.eye(1, self.dimension, dtype=np.float32)[0]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if self._vectorizer is None or self._svd is None:
            return np.stack([self._hash_fallback(t) for t in texts], axis=0)

        tfidf = self._vectorizer.transform(texts)
        dense = self._svd.transform(tfidf).astype(np.float32)
        if dense.shape[1] < self.dimension:
            pad = np.zeros((dense.shape[0], self.dimension - dense.shape[1]), dtype=np.float32)
            dense = np.concatenate([dense, pad], axis=1)
        elif dense.shape[1] > self.dimension:
            dense = dense[:, : self.dimension]
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return dense / norms


class OpenAICompatibleEmbeddingClient(EmbeddingClient):
    """对接 OpenAI-compatible / vLLM Embeddings 接口，失败时按策略抛错或降级离线 LSA 编码器。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dimension: int = 512,
        timeout_seconds: float = 20.0,
        fallback: OfflineLSAEmbeddingClient | None = None,
        strict: bool = False,
    ) -> None:
        self._strict = strict
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self.dimension = dimension
        self._timeout = timeout_seconds
        self._fallback = fallback or OfflineLSAEmbeddingClient(dimension=dimension)
        self.mode = "openai_compatible"

    def fit_corpus(self, texts: list[str]) -> None:
        if not self._strict:
            self._fallback.fit_corpus(texts)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {"model": self._model, "input": texts}
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(f"{self._base_url}/embeddings", headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
            vectors = [item["embedding"] for item in sorted(body["data"], key=lambda x: x["index"])]
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.shape != (len(texts), self.dimension) or not np.isfinite(arr).all():
                raise StorageError(
                    f"向量接口形状 {arr.shape} 与预期 ({len(texts)}, {self.dimension}) 不符或含非法数值。"
                    "请核对 EMBEDDING_DIM 并使用同一模型重建索引。"
                )
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 1e-8, norms, 1.0)
            return arr / norms
        except StorageError:
            raise
        except Exception as exc:
            if self._strict:
                raise StorageError("规程向量服务暂不可用，请稍后重试。") from exc
            logger.warning("外部 Embedding 接口不可用，自动降级为离线 LSA 向量器: %s", exc)
            self.mode = "offline_lsa_fallback"
            return self._fallback.embed_texts(texts)


def _find_local_bge_dir(settings: Settings) -> Path | None:
    if settings.embedding_model_path.strip():
        p = Path(settings.embedding_model_path.strip())
        if p.is_dir() and (p / "config.json").is_file():
            return p
        return None
    for cand in _DEFAULT_BGE_CANDIDATE_DIRS:
        if cand.is_dir() and (cand / "config.json").is_file():
            return cand
    return None


def create_embedding_client(settings: Settings) -> EmbeddingClient:
    """根据环境变量构建 Embedding 客户端：优先外部 OpenAI-compatible 或本地真实 BGE 语义向量，缺失时回退离线 LSA。"""
    offline_dim = settings.embedding_dim if settings.embedding_mode == "offline" else min(settings.embedding_dim, 128)
    offline = OfflineLSAEmbeddingClient(dimension=offline_dim)
    if settings.embedding_mode == "offline":
        return offline

    has_remote = bool(settings.embedding_base_url.strip() and settings.embedding_api_key.strip())
    if settings.embedding_mode == "openai" or (settings.embedding_mode == "auto" and has_remote):
        return OpenAICompatibleEmbeddingClient(
            base_url=settings.embedding_base_url or "http://localhost:8000/v1",
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dim,
            timeout_seconds=settings.llm_timeout_seconds,
            fallback=offline,
            strict=True,
        )

    bge_dir = _find_local_bge_dir(settings)
    if settings.embedding_mode == "local_bge":
        if bge_dir is None:
            raise StorageError(
                "EMBEDDING_MODE=local_bge 要求本地存在 BAAI/bge-small-zh-v1.5 权重目录（通过 EMBEDDING_MODEL_PATH 指定）。"
            )
        return LocalBGEEmbeddingClient(bge_dir)

    if settings.embedding_mode == "auto" and bge_dir is not None:
        try:
            client = LocalBGEEmbeddingClient(bge_dir)
            logger.info("已自动加载本地真实中文语义向量模型 %s (dim=%d)。", client.mode, client.dimension)
            return client
        except Exception as exc:
            logger.warning("本地 BGE 向量模型不可用（%s），自动回退离线 LSA 向量器。", exc)

    logger.info("未配置外部或本地语义 Embedding 模型，自动切换至离线无监督 LSA 向量模式。")
    return offline
