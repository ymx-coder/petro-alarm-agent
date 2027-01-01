"""Build a reproducible public-incident retrieval corpus and embed it without fallback."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from petro_alarm_agent.adapters.embeddings import OpenAICompatibleEmbeddingClient

DATA = Path(__file__).with_name("noaa_manifest.json")
SOURCE = "https://incidentnews.noaa.gov/raw/incidents.csv"
CANDIDATES = re.compile(
    r"\b(pipeline|refinery|wellhead|tank|crude|facility|terminal|platform|well|gas|barge)\b", re.I
)
QUERIES = re.compile(r"\b(pipeline|refinery|wellhead)\b", re.I)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load(path: Path, create: bool = False):
    """Freeze by source ID and field hashes so later additions cannot change scores."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {r["id"]: r for r in rows}
    if len(rows) != len(index):
        raise ValueError("Duplicate incident ID")
    if create:
        items = {}
        for key, row in sorted(index.items(), key=lambda pair: int(pair[0])):
            name, body = row["name"].strip(), row["description"].strip()
            if row["open_date"] >= "1985" and name and body and CANDIDATES.search(name):
                items[key] = [digest(body), digest(name) if QUERIES.search(name) else None]
        manifest = {
            "source": SOURCE,
            "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "ids": items,
        }
        with DATA.open("x", encoding="utf-8") as out:
            json.dump(manifest, out, indent=2)
            out.write("\n")
    docs, queries = {}, {}
    for key, (body_hash, title_hash) in json.loads(DATA.read_bytes())["ids"].items():
        row = index[key]
        body, name = row["description"].strip(), row["name"].strip()
        if digest(body) != body_hash or (title_hash and digest(name) != title_hash):
            raise ValueError(f"NOAA source field changed for {key}. Use the archived source.")
        docs[key] = body
        if title_hash:
            queries[key] = name
    if len(docs) != 898 or len(queries) != 218 or len(set(queries.values())) != 218:
        raise ValueError("Unexpected corpus or duplicate queries")
    if any(name.casefold() in docs[key].casefold() for key, name in queries.items()):
        raise ValueError("Verbatim title in its own description")
    return docs, queries


def encode(docs, queries, directory):
    """One request per batch. Write completed batches atomically on the local machine."""
    client = OpenAICompatibleEmbeddingClient(
        base_url=os.environ["EMBEDDING_BASE_URL"],
        api_key="",
        model="BAAI/bge-m3",
        dimension=1024,
        timeout_seconds=180,
        strict=True,
        max_retries=0,
    )
    directory.mkdir(parents=True, exist_ok=True)
    for kind, texts in (("documents", docs), ("queries", queries)):
        start = time.monotonic()
        chunks = []
        for offset in range(0, len(texts), 16):
            batch = list(texts.values())[offset : offset + 16]
            key = digest(json.dumps(batch, ensure_ascii=False))
            dest = directory / f"{kind}_{key}.npy"
            if not dest.exists():
                vectors = client.embed_texts(batch)
                tmp = dest.with_suffix(".tmp.npy")
                np.save(tmp, vectors)
                tmp.replace(dest)
            vectors = np.load(dest, allow_pickle=False)
            if vectors.shape != (len(batch), 1024) or not np.allclose(
                np.linalg.norm(vectors, axis=1), 1, atol=1e-4
            ):
                raise ValueError("Expected unit-length BGE-M3 embeddings")
            chunks.append(vectors)
            print(
                kind,
                offset + len(batch),
                len(texts),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        np.save(directory / f"{kind}.npy", np.concatenate(chunks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--encode", type=Path)
    args = parser.parse_args()
    docs, queries = load(args.csv, args.freeze)
    print(f"{len(docs)} documents, {len(queries)} queries", flush=True)
    if args.encode:
        encode(docs, queries, args.encode)
