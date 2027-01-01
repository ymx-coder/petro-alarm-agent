"""Serve the official BAAI/bge-m3 dense ONNX model from a read-only local mount."""

import asyncio
import base64
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

MODEL = "BAAI/bge-m3"
DIM = 1024
THREADS = int(os.getenv("BGE_THREADS", "6"))
MAX_TOKENS = int(os.getenv("BGE_MAX_TOKENS", "2048"))
if not 1 <= THREADS <= 32 or not 2 <= MAX_TOKENS <= 8192:
    raise ValueError("Expected 1..32 BGE_THREADS and 2..8192 BGE_MAX_TOKENS")


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = Field(default=None, strict=True)


class InvalidInput(ValueError):
    pass


def batches(encoded):
    """Keep adjacent lengths together and cap both padding and attention memory."""
    batch = []
    for idx in sorted(range(len(encoded)), key=lambda i: len(encoded[i])):
        length = len(encoded[idx])
        if batch and (
            len(batch) >= 16
            or (len(batch) + 1) * length > 1024
            or length > 2 * len(encoded[batch[0]]) + 8
        ):
            yield batch
            batch = []
        batch.append(idx)
    if batch:
        yield batch


class Encoder:
    def __init__(self, directory: Path):
        for name in ("model.onnx", "model.onnx_data", "tokenizer.json"):
            path = directory / name
            if not path.is_file() or (directory / (name + ".aria2")).exists():
                raise RuntimeError(f"Missing or incomplete model file: {name}")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("<pad>")
        if self.pad is None:
            raise RuntimeError("Tokenizer lacks the XLM-R padding token")

        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        # Check the exported pooling head against the first token before serving it.
        ids = np.array([self.tokenizer.encode("设备运行。").ids], dtype=np.int64)
        hidden, sentence = self.session.run(
            ["token_embeddings", "sentence_embedding"],
            {"input_ids": ids, "attention_mask": np.ones_like(ids)},
        )
        if sentence.shape != (1, DIM) or not np.allclose(
            self.normalize(hidden[:, 0]), self.normalize(sentence), atol=1e-5
        ):
            raise RuntimeError("Model pooling does not match normalized BGE-M3 CLS")

    @staticmethod
    def normalize(vectors):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 1e-12).any():
            raise RuntimeError("Invalid embedding returned by ONNX Runtime")
        return (vectors / norms).astype("<f4", copy=False)

    def encode(self, body: EmbeddingRequest):
        texts = [body.input] if isinstance(body.input, str) else body.input
        if body.model.lower() not in {MODEL.lower(), "bge-m3"}:
            raise InvalidInput(f"Expected model {MODEL}")
        if body.dimensions not in (None, DIM):
            raise InvalidInput(f"This model supports only {DIM} dimensions")
        if not 1 <= len(texts) <= 128 or any(not text.strip() for text in texts):
            raise InvalidInput("Provide 1..128 nonempty text inputs")
        encoded = self.tokenizer.encode_batch(texts, add_special_tokens=True)
        lengths = [len(item) for item in encoded]
        for i, length in enumerate(lengths):
            if length > MAX_TOKENS:
                raise InvalidInput(
                    f"input[{i}] has {length} tokens including special tokens, limit {MAX_TOKENS}"
                )
        data = [None] * len(texts)
        n_batches = padded = 0
        for indices in batches(encoded):
            width = lengths[indices[-1]]
            ids = np.full((len(indices), width), self.pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(indices):
                ids[row, : lengths[i]] = encoded[i].ids
                mask[row, : lengths[i]] = 1
            (values,) = self.session.run(
                ["sentence_embedding"], {"input_ids": ids, "attention_mask": mask}
            )
            vectors = self.normalize(values)
            n_batches += 1
            padded += ids.size
            for i, vector in zip(indices, vectors, strict=True):
                value = (
                    base64.b64encode(vector.tobytes()).decode("ascii")
                    if body.encoding_format == "base64"
                    else vector.tolist()
                )
                data[i] = {"object": "embedding", "index": i, "embedding": value}
        tokens = sum(lengths)
        result = JSONResponse(
            {
                "object": "list",
                "model": MODEL,
                "data": data,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            }
        )
        return result, len(texts), tokens, n_batches, padded - tokens


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.encoder = Encoder(Path(os.getenv("BGE_MODEL_DIR", "/models/bge")))
    app.state.lock = asyncio.Lock()
    app.state.created = int(time.time())
    app.state.stats = dict(
        requests=0,
        successful_requests=0,
        failures=0,
        inputs=0,
        tokens=0,
        batches=0,
        padding_tokens=0,
        processing_seconds=0.0,
    )
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL,
        "dimensions": DIM,
        "max_tokens": MAX_TOKENS,
        "provider": "CPUExecutionProvider",
        "onnxruntime": ort.__version__,
        "threads": THREADS,
        "pooling": "cls",
        "normalized": True,
        "stats": dict(app.state.stats),
    }


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL,
                "object": "model",
                "created": app.state.created,
                "owned_by": "BAAI",
            }
        ],
    }


@app.post("/v1/embeddings")
async def embeddings(body: EmbeddingRequest, request: Request):
    state = request.app.state
    stats = state.stats
    stats["requests"] += 1
    # One ORT call at a time bounds CPU and RAM while leaving health checks responsive.
    async with state.lock:
        started = time.perf_counter()
        try:
            result, count, tokens, n_batches, pad = await asyncio.to_thread(
                state.encoder.encode, body
            )
        except InvalidInput as exc:
            stats["failures"] += 1
            return JSONResponse(
                {"error": {"message": str(exc), "type": "invalid_request_error"}},
                status_code=400,
            )
        except Exception:
            stats["failures"] += 1
            raise
        stats["successful_requests"] += 1
        stats["inputs"] += count
        stats["tokens"] += tokens
        stats["batches"] += n_batches
        stats["padding_tokens"] += pad
        stats["processing_seconds"] += time.perf_counter() - started
        return result
