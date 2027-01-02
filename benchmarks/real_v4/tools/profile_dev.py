"""Benchmark decision-invariant dispatch on fixed development titles only.

Run each mode in its own container with the same model configuration.
No response cache or held-out data is used by this benchmark.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from archive import ROOT, Archive, corpus, vectors
from split import read


def dev_inputs(src, root):
    manifest = json.loads((ROOT / "dev.json").read_bytes())
    docs, _ = corpus(src)
    rows = read(src)
    local = {i: rows[i] for i in manifest["corpus"]}
    titles = {i: rows[i]["name"] for i in manifest["positive"] + manifest["negative"]}
    old = dict(
        zip(
            docs,
            vectors(root / "vectors/documents.npy", {i: r["description"] for i, r in docs.items()}),
            strict=True,
        )
    )
    fresh = {i: r["description"] for i, r in local.items() if i not in docs}
    d = root / "v3-abstention/dev"
    old.update(zip(fresh, vectors(d / "documents.npy", fresh), strict=True))
    return local, np.stack([old[i] for i in local]), titles, vectors(d / "queries.npy", titles)


def audit(tasks, weights):
    from archive import invariant, policy

    previous = json.loads((ROOT / "dev_choices.json").read_bytes())
    checks = 0
    skipped = 0
    for task, row in zip(tasks, previous, strict=True):
        _, order, scores = task
        assert row["order"] == order and row["reply"].strip() in list("ABCDEZ")
        fixed, selection = invariant(scores, weights)
        if fixed:
            skipped += 1
            for token in "ABCDEZ":
                assert selection == policy.decide(scores, token, weights)[0]
                checks += 1
    return {"invariant": skipped, "counterfactual_checks": checks}


def profile(src, root, mode, output):
    local, dv, titles, qv = dev_inputs(src, root)
    t0 = time.perf_counter()
    db = Archive(local, dv)
    t1 = time.perf_counter()
    tasks = list(db.prepare(list(titles.values()), qv))
    t2 = time.perf_counter()
    analysis = audit(tasks, db.weights)
    print(analysis, flush=True)
    if mode == "audit":
        return
    assert mode in ("all", "adaptive")
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda t: db.resolve(t, force_model=mode == "all"), tasks))
    report = dict(
        mode=mode,
        setup_ms=(t1 - t0) * 1000,
        rank_ms=(t2 - t1) * 1000,
        dispatch_s=time.perf_counter() - start,
        calls=sum(r["model_reply"] is not None for r in results),
        **analysis,
        rows=[dict(id=i, **r) for i, r in zip(titles, results, strict=True)],
    )
    print({k: v for k, v in report.items() if k != "rows"})
    with output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    profile(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
