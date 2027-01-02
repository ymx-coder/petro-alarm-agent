"""规程向量化：支持本地 BAAI/bge-small-zh-v1.5 语义向量、OpenAI-compatible 接口与离线 LSA 回退。"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
_LOCAL_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_MAX_EMBEDDING_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_RETRY_AFTER_SECONDS = 30.0


def _retry_after_seconds(headers: Any) -> float | None:
    """解析 Retry-After（秒数或 HTTP 日期），无/非法时返回 None。"""
    raw = None
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
    except Exception:
        return None
    if not raw:
        return None
    raw = str(raw).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def is_local_base_url(base_url: str) -> bool:
    """判断 OpenAI-compatible 端点是否指向显式配置的本地回环推理服务（无需 API Key）。"""
    cleaned = base_url.strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    return parsed.scheme in {"http", "https"} and host in _LOCAL_LOOPBACK_HOSTS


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
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise StorageError(
                "未安装可选依赖 sentence-transformers，无法启用 local_bge 向量模型。"
                "请先执行: pip install 'petro-alarm-agent[embedding-bge]'"
            ) from exc

        self._model_path = str(model_path)
        self._model: Any = SentenceTransformer(
            self._model_path, device=device, local_files_only=True
        )
        getter = getattr(self._model, "get_embedding_dimension", None)
        if getter is None:
            getter = self._model.get_sentence_embedding_dimension
        dim = getter()
        self.dimension = int(dim) if dim else 512
        self.mode = f"local_bge:{Path(self._model_path).name}"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        capped = [str(t)[:2000] for t in texts]
        parts = []
        for i in range(0, len(capped), 256):
            parts.append(
                np.asarray(
                    self._model.encode(
                        capped[i : i + 256],
                        batch_size=32,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    ),
                    dtype=np.float32,
                )
            )
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, self.dimension), dtype=np.float32)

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
        """在原始文档语料上原子拟合无监督 TF-IDF + 低秩 SVD；语料不足或词表为空时重置并回退哈希。"""
        next_vec: TfidfVectorizer | None = None
        next_svd: TruncatedSVD | None = None
        if len(texts) >= 4:
            vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 3),
                sublinear_tf=True,
                min_df=self._min_df,
                max_features=8000,
            )
            try:
                tfidf = vec.fit_transform(texts)
            except ValueError:
                tfidf = None
            if tfidf is not None:
                n_comp = min(self._svd_rank, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
                if n_comp >= 2:
                    svd = TruncatedSVD(n_components=n_comp, random_state=42)
                    try:
                        svd.fit(tfidf)
                    except Exception as exc:
                        logger.warning("LSA SVD 拟合失败，回退哈希向量: %s", exc)
                    else:
                        next_vec = vec
                        next_svd = svd
        # 原子切换状态，避免小语料或空词表残留上一次拟合的旧模型
        self._vectorizer = next_vec
        self._svd = next_svd

    def _hash_fallback(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        cleaned = text.strip().lower()
        if not cleaned:
            return vec
        grams = (
            [cleaned]
            if len(cleaned) == 1
            else [cleaned[i : i + 2] for i in range(len(cleaned) - 1)]
        )
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
            slot = int.from_bytes(digest[:2], "little") % self.dimension
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[slot] += sign
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            # 偶发正负哈希完全抵消时回退整串确定性哈希，保证非空文本区分度
            digest = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=4).digest()
            slot = int.from_bytes(digest[:2], "little") % self.dimension
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[slot] = sign
            norm = 1.0
        return vec / norm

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
        oov_mask = norms[:, 0] <= 1e-8
        safe_norms = np.where(norms > 1e-8, norms, 1.0)
        normalized = dense / safe_norms
        if oov_mask.any():
            for idx in np.flatnonzero(oov_mask):
                normalized[idx] = self._hash_fallback(texts[idx])
        return normalized


class OpenAICompatibleEmbeddingClient(EmbeddingClient):
    """对接 OpenAI-compatible / vLLM Embeddings 接口，支持瞬时 429/5xx 重试与严格索引校验。"""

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
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.2,
        max_response_bytes: int = _MAX_EMBEDDING_RESPONSE_BYTES,
    ) -> None:
        self._strict = strict
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self.dimension = dimension
        self._timeout = timeout_seconds
        self._fallback = fallback or OfflineLSAEmbeddingClient(dimension=dimension)
        self._max_retries = max(0, max_retries)
        self._retry_backoff = max(0.0, retry_backoff_seconds)
        self._max_response_bytes = max(1024, int(max_response_bytes))
        self._shared_mode = "openai_compatible"
        self._mode_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            f"embedding_mode_{id(self)}", default=None
        )

    @property
    def mode(self) -> str:  # type: ignore[override]
        return self._mode_var.get() or self._shared_mode

    @mode.setter
    def mode(self, value: str) -> None:
        self._mode_var.set(value)
        self._shared_mode = value

    def fit_corpus(self, texts: list[str]) -> None:
        if not self._strict:
            self._fallback.fit_corpus(texts)

    def _parse_response_vectors(self, body: Any, expected_count: int) -> np.ndarray:
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise StorageError("向量接口响应缺少合法 data 数组。")
        data = body["data"]
        if len(data) != expected_count:
            raise StorageError(
                f"向量接口返回条目数 {len(data)} 与请求数量 {expected_count} 不一致。"
            )

        ordered: list[Any] = [None] * expected_count
        seen: set[int] = set()
        for item in data:
            if not isinstance(item, dict) or "index" not in item or "embedding" not in item:
                raise StorageError("向量接口返回条目缺少 index 或 embedding 字段。")
            idx = item["index"]
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise StorageError(f"向量接口返回非法 index 类型: {idx!r}")
            if idx < 0 or idx >= expected_count or idx in seen:
                raise StorageError(
                    f"向量接口返回重复或越界 index={idx}（预期 0..{expected_count - 1} 唯一覆盖）。"
                )
            seen.add(idx)
            ordered[idx] = item["embedding"]

        if len(seen) != expected_count:
            raise StorageError("向量接口返回 index 未完整覆盖 0..N-1。")

        try:
            arr = np.asarray(ordered, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise StorageError("向量接口返回数据无法转换为浮点矩阵。") from exc

        if arr.shape != (expected_count, self.dimension) or not np.isfinite(arr).all():
            raise StorageError(
                f"向量接口形状 {arr.shape} 与预期 ({expected_count}, {self.dimension}) 不符或含非法数值。"
                "请核对 EMBEDDING_DIM 并使用同一模型重建索引。"
            )
        norms = np.linalg.norm(arr.astype(np.float64), axis=1, keepdims=True)
        if bool((norms <= 1e-8).any()):
            raise StorageError("向量服务返回零或近零向量，无法定义余弦方向。")
        return (arr / norms).astype(np.float32)

    def _post_limited(
        self, client: httpx.Client, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, Any, bytes]:
        chunks: list[bytes] = []
        total = 0
        deadline = time.monotonic() + float(self._timeout)
        with client.stream(
            "POST", f"{self._base_url}/embeddings", headers=headers, json=payload
        ) as resp:
            for chunk in resp.iter_bytes():
                if time.monotonic() > deadline:
                    raise TimeoutError("向量接口响应超过总截止时间，已中止读取。")
                total += len(chunk)
                if total > self._max_response_bytes:
                    raise ValueError(
                        f"向量接口响应体超过上限 {self._max_response_bytes} 字节，已中止读取。"
                    )
                chunks.append(chunk)
            return resp.status_code, resp.headers, b"".join(chunks)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if len(texts) > 32:
            parts = []
            for start in range(0, len(texts), 32):
                part = self._embed_batch(texts[start : start + 32])
                if self.mode == "offline_lsa_fallback":
                    # A document batch is one vector space. A later remote
                    # success must never relabel mixed fallback/remote rows.
                    if self._strict:
                        raise StorageError("严格向量模式不能降级。")
                    self.mode = "offline_lsa_fallback"
                    return self._fallback.embed_texts(texts)
                parts.append(part)
            return np.concatenate(parts, axis=0)
        return self._embed_batch(texts)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {"model": self._model, "input": texts}
        try:
            body: Any = None
            with httpx.Client(timeout=self._timeout) as client:
                for attempt in range(self._max_retries + 1):
                    try:
                        # 流式限字节读取，超大响应在读入内存前中止。
                        status, resp_headers, raw_body = self._post_limited(
                            client, headers, payload
                        )
                        if status in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                            delay = self._retry_backoff * (attempt + 1)
                            retry_after = _retry_after_seconds(resp_headers)
                            if retry_after is not None:
                                delay = max(
                                    delay, min(retry_after, _MAX_RETRY_AFTER_SECONDS)
                                )
                            time.sleep(delay)
                            continue
                        if status >= 400:
                            request = httpx.Request(
                                "POST",
                                f"{self._base_url}/embeddings",
                                headers=headers,
                            )
                            response = httpx.Response(
                                status, content=raw_body[:4096], request=request
                            )
                            raise httpx.HTTPStatusError(
                                f"向量接口返回 HTTP {status}",
                                request=request,
                                response=response,
                            )
                        body = json.loads(raw_body.decode("utf-8", errors="replace"))
                        break
                    except httpx.TransportError:
                        # 超时之外的瞬时网络错误（连接重置、读错误等）同样重试。
                        if attempt < self._max_retries:
                            time.sleep(self._retry_backoff * (attempt + 1))
                            continue
                        raise
            vectors = self._parse_response_vectors(body, len(texts))
            # 远程恢复成功后 mode 必须恢复，不能永久停留在降级标注。
            self.mode = "openai_compatible"
            return vectors
        except StorageError as exc:
            if self._strict:
                raise
            logger.warning("向量接口响应畸形，降级离线 LSA: %s", exc)
            self.mode = "offline_lsa_fallback"
            return self._fallback.embed_texts(texts)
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
    """根据环境变量构建 Embedding 客户端：支持远程、显式本地无密钥 OpenAI-compatible 端点、本地 BGE 与离线 LSA 回退。"""
    offline_dim = (
        settings.embedding_dim
        if settings.embedding_mode == "offline"
        else min(settings.embedding_dim, 128)
    )
    offline = OfflineLSAEmbeddingClient(dimension=offline_dim)
    if settings.embedding_mode == "offline":
        return offline

    base_url = settings.embedding_base_url.strip()
    api_key = settings.embedding_api_key.strip()
    has_endpoint = bool(base_url and (api_key or is_local_base_url(base_url)))
    if settings.embedding_mode == "openai" or (settings.embedding_mode == "auto" and has_endpoint):
        resolved_url = base_url or "http://127.0.0.1:8000/v1"
        if not api_key and not is_local_base_url(resolved_url):
            logger.warning(
                "EMBEDDING_BASE_URL=%s 为远程地址但未配置 EMBEDDING_API_KEY，请求可能被远端鉴权拒绝。",
                resolved_url,
            )
        return OpenAICompatibleEmbeddingClient(
            base_url=resolved_url,
            api_key=api_key,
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
            logger.info(
                "已自动加载本地真实中文语义向量模型 %s (dim=%d)。",
                client.mode,
                client.dimension,
            )
            return client
        except Exception as exc:
            logger.warning("本地 BGE 向量模型不可用（%s），自动回退离线 LSA 向量器。", exc)

    logger.info("未配置外部或本地语义 Embedding 模型，自动切换至离线无监督 LSA 向量模式。")
    return offline
