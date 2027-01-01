"""Freeze an independent NOAA v3 development and test split before any model outcome."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "real_v1" / "noaa_manifest.json"
V2 = HERE.parent / "real_v2" / "holdout_manifest.json"
MANIFEST = HERE / "manifest.json"
SEED = "petro-noaa-v3-rejection-independent-20270101"
FIELDS = ("name", "description", "location", "open_date", "commodity")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean(value: str) -> str:
    return " ".join(value.casefold().split())


def read(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    rows = {r["id"]: {k: r[k].strip() for k in FIELDS} for r in source}
    if len(rows) != len(source):
        raise ValueError("Duplicate NOAA IDs")
    return rows


def create(path: Path) -> dict:
    rows = read(path)
    old = json.loads(V1.read_text(encoding="utf-8"))["ids"]
    old_test = json.loads(V2.read_text(encoding="utf-8"))
    excluded = set(old) | set(old_test["fields"])
    names = {clean(rows[k]["name"]) for k in excluded}
    bodies = {clean(rows[k]["description"]) for k in excluded}
    eligible = []
    for k in sorted(set(rows) - excluded, key=lambda k: sha(SEED + ":" + k)):
        r = rows[k]
        name, body = clean(r["name"]), clean(r["description"])
        if r["open_date"] < "1985" or not name or not body or name in names or body in bodies:
            continue
        names.add(name)
        bodies.add(body)
        eligible.append(k)
    # Test corpus size and positive denominator match v2; enlarge negative set.
    test_docs = eligible[:898]
    nonverbatim = lambda k: clean(rows[k]["name"]) not in clean(rows[k]["description"])
    test_pos = [k for k in test_docs if nonverbatim(k)][:100]
    remaining = eligible[898:]
    test_neg = [k for k in remaining if nonverbatim(k)][:60]
    remaining = [k for k in remaining if k not in set(test_neg)]
    # Reuse only v1 development documents, not any v2 test text. Replace 100
    # v1 distractors with fresh development docs for a more varied cohort.
    new_dev = remaining[:100]
    new_pos = [k for k in new_dev if nonverbatim(k)][:60]
    dev_neg = [k for k in remaining[100:] if nonverbatim(k)][:60]
    old_pos = sorted((k for k, v in old.items() if v[1]), key=lambda k: sha(SEED + ":dev:" + k))[:40]
    retain = set(old_pos)
    distractors = [k for k in old if k not in retain]
    old_dev = [k for k in old if k not in set(distractors[-100:])]
    dev_docs = old_dev + new_dev
    manifest = {
        "source": "https://incidentnews.noaa.gov/raw/incidents.csv",
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seed": SEED,
        "prior_manifests": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (V1, V2)},
        "dev": {"corpus": dev_docs, "positive": old_pos + new_pos, "negative": dev_neg, "reused_v1": old_dev},
        "test": {"corpus": test_docs, "positive": test_pos, "negative": test_neg},
        "fields": {k: {f: sha(rows[k][f]) for f in FIELDS} for k in dev_docs + dev_neg + test_docs + test_neg},
    }
    for split in ("dev", "test"):
        s = manifest[split]
        if len(s["corpus"]) != 898 or len(s["positive"]) != 100 or len(s["negative"]) != 60:
            raise ValueError(f"Insufficient records in {split}")
        if not set(s["positive"]) <= set(s["corpus"]) or set(s["negative"]) & set(s["corpus"]):
            raise ValueError("Invalid labels")
    if (set(dev_docs) | set(dev_neg)) & (set(test_docs) | set(test_neg)):
        raise ValueError("Development/test overlap")
    if excluded & (set(test_docs) | set(test_neg)):
        raise ValueError("Prior corpus overlap")
    with MANIFEST.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def load(path: Path, split: str):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("Require exact frozen CSV snapshot")
    for p in (V1, V2):
        if hashlib.sha256(p.read_bytes()).hexdigest() != manifest["prior_manifests"][p.name]:
            raise ValueError("Prior manifest changed")
    s = manifest[split]
    rows = read(path)
    for k in s["corpus"] + s["negative"]:
        if any(sha(rows[k][f]) != v for f, v in manifest["fields"][k].items()):
            raise ValueError(f"Field fingerprint mismatch: {k}")
    return {k: rows[k] for k in s["corpus"]}, {k: rows[k]["name"] for k in s["positive"] + s["negative"]}, set(s["positive"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    m = create(args.csv)
    print({s: {k: len(v) for k, v in m[s].items()} for s in ("dev", "test")})
