"""Stable semantic hashes and ordinary record consistency for source manifests."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def strict_json_loads(text: str) -> Any:
    """Reject ambiguous duplicate keys and numbers outside the JSON contract."""

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON object key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON number")
        return result

    return json.loads(
        text,
        object_pairs_hook=unique_pairs,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def canonical_json_sha256(data: Any) -> str:
    encoded = json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_source_manifest(manifest: Any, corpus: Any) -> None:
    """Verify declared corpus and per-record provenance, including older manifests."""
    if not isinstance(manifest, dict):
        raise ValueError("来源清单必须是对象。")
    if not isinstance(corpus, list):
        raise ValueError("规程语料必须为数组。")
    if "sops_sha256" in manifest and manifest["sops_sha256"] != canonical_json_sha256(corpus):
        raise ValueError("来源清单不匹配当前语料。")
    if "documents_count" in manifest:
        count = manifest["documents_count"]
        if type(count) is not int or count != len(corpus):
            raise ValueError("来源清单文档数量不匹配。")
    if "sources" not in manifest:
        if "unique_articles_count" in manifest:
            raise ValueError("来源清单缺少来源列表。")
        return
    sources = manifest["sources"]
    if not isinstance(sources, list) or any(not isinstance(row, dict) for row in sources):
        raise ValueError("来源列表必须为对象数组。")
    # Legacy manifests without per-document records can still use their
    # corpus-level hash. An explicit document count requires full coverage.
    if (
        not sources
        and "documents_count" not in manifest
        and "unique_articles_count" not in manifest
    ):
        return
    indexed = {}
    for doc in corpus:
        key = doc.get("doc_id") if isinstance(doc, dict) else None
        if not isinstance(key, str) or not key.strip() or key in indexed:
            raise ValueError("来源核对需要唯一且非空的规程 doc_id。")
        indexed[key] = doc
    seen = set()
    require_hash = any("content_sha256" in row for row in sources) or "content_sha256" in str(
        manifest.get("hash_definition", "")
    )
    for row in sources:
        key = row.get("doc_id")
        if not isinstance(key, str) or key not in indexed or key in seen:
            raise ValueError("来源清单有重复或不属于语料的 doc_id。")
        seen.add(key)
        if require_hash:
            content = indexed[key].get("content")
            if (
                not isinstance(content, str)
                or row.get("content_sha256") != hashlib.sha256(content.encode("utf-8")).hexdigest()
            ):
                raise ValueError(f"来源清单内容指纹不匹配: {key}")
    if seen != set(indexed):
        raise ValueError("来源清单未覆盖全部规程。")
    if "unique_articles_count" in manifest:
        urls = [row.get("url") for row in sources]
        count = manifest["unique_articles_count"]
        if (
            any(not isinstance(url, str) or not url.strip() for url in urls)
            or type(count) is not int
            or count != len(set(urls))
        ):
            raise ValueError("来源清单独立文章数量不匹配。")
