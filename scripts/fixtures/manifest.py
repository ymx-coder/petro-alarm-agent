"""Stable semantic hashes for demo corpus and source manifests."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json_sha256(data: Any) -> str:
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
