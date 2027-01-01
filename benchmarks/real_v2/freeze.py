"""Frozen, disjoint NOAA incident corpus. No titles are indexed."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "real_v1" / "noaa_manifest.json"
OUT = HERE / "holdout_manifest.json"
SEED = "petro-real-v2-independent-20270101"
FIELDS = ("name", "description", "location", "open_date", "commodity")
def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
def rank(k):
    return digest(SEED + ":" + k)
def clean(value):
    return " ".join(value.casefold().split())
def read(csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["id"]: {k: r[k].strip() for k in FIELDS} for r in csv.DictReader(f)}
    return rows
def create(csv_path):
    rows = read(csv_path)
    old = json.loads(V1.read_text(encoding="utf-8"))["ids"]
    seen_titles = {clean(rows[i]["name"]) for i in old}
    seen_bodies = {clean(rows[i]["description"]) for i in old}
    eligible = []
    for i in sorted(set(rows)-set(old), key=rank):
        r = rows[i]
        name, body = clean(r["name"]), clean(r["description"])
        if r["open_date"] < "1985" or not name or not body or name in seen_titles or body in seen_bodies:
            continue
        seen_titles.add(name); seen_bodies.add(body)
        eligible.append(i)
    # Independent, hash-ordered source records: no inspection of model outcomes.
    # Same candidate size as v1; no known old corpus ID or exact duplicate text.
    candidates = eligible[:898]
    positive = [i for i in candidates if clean(rows[i]["name"]) not in clean(rows[i]["description"])][:100]
    negative = [i for i in eligible[898:] if clean(rows[i]["name"]) not in clean(rows[i]["description"])][:20]
    assert len(candidates)==898 and len(positive)==100 and len(negative)==20
    ids = candidates + negative
    manifest = {"source": "https://incidentnews.noaa.gov/raw/incidents.csv",
                "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "seed": SEED, "v1_manifest_sha256": hashlib.sha256(V1.read_bytes()).hexdigest(),
                "corpus": candidates, "positive": positive, "negative": negative,
                "fields": {i: {k: digest(rows[i][k]) for k in FIELDS} for i in ids}}
    with OUT.open("x",encoding="utf-8") as f:
        json.dump(manifest,f,indent=2); f.write("\n")
    return manifest
def load(csv_path):
    m = json.loads(OUT.read_text(encoding="utf-8"))
    rows = read(csv_path)
    old = set(json.loads(V1.read_text(encoding="utf-8"))["ids"])
    assert not old.intersection(m["fields"])
    assert len(m["corpus"])==898 and len(m["positive"])==100 and len(m["negative"])==20
    assert set(m["positive"]) <= set(m["corpus"]) and not set(m["negative"]) & set(m["corpus"])
    for i, fields in m["fields"].items():
        if any(digest(rows[i][k]) != v for k,v in fields.items()):
            raise ValueError(f"Changed field: {i}")
    return ({i: rows[i] for i in m["corpus"]}, {i: rows[i]["name"] for i in m["positive"] + m["negative"]}, set(m["positive"]))
if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path); p.add_argument("--freeze",action="store_true")
    a=p.parse_args()
    if a.freeze:
        m=create(a.csv); print(len(m["corpus"]),len(m["positive"]),len(m["negative"]))
    else:
        d,q,p=load(a.csv); print(len(d),len(q),len(p))

