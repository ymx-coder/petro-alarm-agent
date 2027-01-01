"""Encode public documents and queries with the verified BGE-M3 service."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "real_v1"))
from noaa import encode, load as old_load
from incidents import vectors
from manifest import load


def main(csv, old, out, split):
    docs, queries, _ = load(csv, split)
    bodies = {k: r["description"] for k, r in docs.items()}
    if split == "dev":
        prior, _ = old_load(csv)
        reused = set(json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))["dev"]["reused_v1"])
        old_v = vectors(old / "documents.npy", prior)
        fresh = {k: v for k, v in bodies.items() if k not in reused}
        encode(fresh, queries, out)
        new_v = vectors(out / "documents.npy", fresh)
        by_id = {k: old_v[i] for i, k in enumerate(prior) if k in reused}
        by_id.update({k: new_v[i] for i, k in enumerate(fresh)})
        matrix = np.array([by_id[k] for k in bodies], dtype="<f4")
        np.save(out / "full_documents.npy", matrix)
    else:
        encode(bodies, queries, out)
        np.save(out / "full_documents.npy", vectors(out / "documents.npy", bodies))
    print(split, "complete", len(docs), len(queries), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    a = p.parse_args()
    main(a.csv, a.old, a.out, a.split)
