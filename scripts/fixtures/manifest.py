"""Stable semantic hashes for demo corpus and source manifests."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json_sha256(data: Any) -> str:
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()



def validate_source_manifest(manifest: Any, corpus: Any) -> None:
    """Validate a semantic hash if present, preserving legacy manifests."""
    if not isinstance(manifest, dict):
        raise ValueError("来源清单必须是对象。")
    if "sops_sha256" in manifest and manifest["sops_sha256"] != canonical_json_sha256(corpus):
        raise ValueError("来源清单不匹配当前语料。")
