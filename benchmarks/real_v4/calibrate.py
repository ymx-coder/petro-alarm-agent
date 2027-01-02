"""Obtain fresh Qwen votes for the new candidate lists on historical development data."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dev_data import corpus
from evidence import Index
from incidents import vectors
from policy import score
from run import answer, blind, ranked
from split import HERE, read


def main(src, root, initial):
    p = json.loads(initial.read_bytes())
    dev = json.loads((HERE / "dev.json").read_bytes())
    docs = {i: r for i, r in corpus(src)[0].items()}
    rows = read(src)
    valid = {i: rows[i] for i in dev["corpus"]}
    titles = {i: rows[i]["name"] for i in dev["positive"] + dev["negative"]}
    old = dict(
        zip(
            docs,
            vectors(root / "vectors/documents.npy", {i: r["description"] for i, r in docs.items()}),
            strict=True,
        )
    )
    fresh = {i: r["description"] for i, r in valid.items() if i not in docs}
    d = root / "v3-abstention/dev"
    old.update(zip(fresh, vectors(d / "documents.npy", fresh), strict=True))
    index = Index(valid, np.stack([old[i] for i in valid]))
    feat = index.search(list(titles.values()), vectors(d / "queries.npy", titles))
    top = ranked(score(feat, p), list(valid))
    cache = root / "v4/calibration.calls"
    cache.mkdir(exist_ok=True)

    def one(item):
        (i, t), rank = item
        order = blind(t, valid, rank)
        return dict(id=i, order=order, **answer(valid, t, order, cache))

    result = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(one, zip(titles.items(), top, strict=True)):
            result.append(row)
            if len(result) % 10 == 0:
                print(len(result), flush=True)
    with (root / "v4/live_choices.json").open("x") as f:
        json.dump(result, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
