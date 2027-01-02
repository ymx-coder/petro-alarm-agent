"""Time and check equivalent hot paths on development records only."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from dev_data import corpus
from evidence import Index, features_for, shortlist, topk
from incidents import vectors


def clock(fn):
    start = time.perf_counter()
    val = fn()
    return val, 1000 * (time.perf_counter() - start)


def run(src, out):
    docs, q = corpus(src)
    dv = vectors(out / "vectors/documents.npy", {k: r["description"] for k, r in docs.items()})
    qv = vectors(out / "v4/dev/queries.npy", q)[:160]
    titles = list(q.values())[:160]
    ix, setup = clock(lambda: Index(docs, dv))
    times = []
    for i in range(6):
        f, scoring = clock(lambda: ix.search(titles, qv))
        ids, pool = clock(lambda f=f: shortlist(f))
        _, pack = clock(lambda f=f, ids=ids: features_for(f, ids))
        mats = [
            f[k] for k in ("rrf", "dense", "word_bm", "char_bm", "pair_bm", "place_cos", "event_bm")
        ]
        full, baseline = clock(
            lambda mats=mats: [np.argsort(-a, axis=1, kind="stable")[:, :8] for a in mats]
        )
        fast, proposed = clock(lambda mats=mats: [topk(a, 8) for a in mats])
        assert all(np.array_equal(b, c) for a, b, c in zip(mats, full, fast, strict=False))
        if i:
            times.append([scoring, pool, pack, baseline, proposed])
    print(
        json.dumps(
            dict(
                index_ms=setup,
                rows=160,
                documents=898,
                rounds=times,
                median_ms=list(np.median(times, axis=0)),
            )
        )
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
