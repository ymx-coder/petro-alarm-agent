"""Paired evaluation of the original v2 pipeline and a locked evidence ranker.

The ranking and model stages see only input titles and public evidence. Scoring
joins record identities after all candidate decisions have been written.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import policy
from evidence import Index
from split import HERE, load, sha

sys.path.insert(0, str(HERE.parent / "real_v2"))
import evaluate as old
from incidents import MODEL, choose, search_by_vector, vectors


def ranked(values, ids):
    return old.ranks(values, ids)


def blind(title, docs, candidates):
    return sorted(candidates, key=lambda k: old.digest(title + "\n" + docs[k]["description"]))


def answer(docs, title, order, cache):
    prompt = old.prompt(title, order, docs, "hybrid")
    key = sha(json.dumps(prompt, ensure_ascii=False).encode())
    file = cache / (key + ".json")
    if not file.exists():
        response = choose(prompt)
        tmp = file.with_suffix(".part")
        tmp.write_text(json.dumps(response))
        tmp.replace(file)
    return dict(call=key, **json.loads(file.read_bytes()))


def scorecard(rows, mode):
    labels = json.loads((HERE / "manifest.json").read_bytes())
    pos = set(labels["positive"])
    neg = set(labels["negative"])
    assert len(rows) == len(pos | neg) and {r["id"] for r in rows} == pos | neg
    p = [r for r in rows if r["id"] in pos]
    n = [r for r in rows if r["id"] in neg]

    def valid(r):
        return r[mode]["reply"].strip() in list("ABCDEZ")

    correct = sum(valid(r) and r[mode]["selected"] == r["id"] for r in p)
    rejected = sum(valid(r) and r[mode]["selected"] is None for r in n)
    return dict(
        positive=len(p),
        correct=correct,
        negative=len(n),
        rejected=rejected,
        missed_positive=sum(r[mode]["selected"] is None for r in p),
        invalid=sum(not valid(r) for r in rows),
        top1=sum(r[mode]["rank"][0] == r["id"] for r in p),
        top5=sum(r["id"] in r[mode]["rank"] for r in p),
        both_85=correct * 100 >= 85 * len(p) and rejected * 100 >= 85 * len(n),
    )


def freeze():
    paths = [
        *HERE.glob("*.py"),
        *HERE.glob("*.json"),
        *(
            HERE.parent / "real_v2" / p
            for p in (
                "evaluate.py",
                "development.py",
                "compare_extra.py",
                "decision.py",
                "decision_config.json",
                "rank_config.json",
                "freeze.py",
            )
        ),
        *(HERE.parent / "real_v1" / p for p in ("incidents.py", "noaa.py", "noaa_manifest.json")),
    ]
    return {
        p.relative_to(HERE.parent).as_posix(): sha(p.read_bytes())
        for p in sorted(paths)
        if p.name != "lock.json"
    }


def run(src, folder, output):
    lock = json.loads((HERE / "lock.json").read_bytes())
    if lock != freeze():
        raise ValueError("Evaluator changed after lock")
    if output.exists():
        raise FileExistsError(output)
    cache = output.with_suffix(".calls")
    cache.mkdir(exist_ok=True)
    started = time.monotonic()
    docs, queries = load(src)
    bodies = {i: r["description"] for i, r in docs.items()}
    dv = vectors(folder / "documents.npy", bodies)
    qv = vectors(folder / "queries.npy", queries)
    meta = (
        httpx.get(os.environ["LLM_BASE_URL"].rstrip("/") + "/models", timeout=30, trust_env=False)
        .raise_for_status()
        .json()
    )
    info = next(m["meta"] for m in meta["data"] if m["id"] == MODEL)
    assert info["n_params"] == 8190735360 and info["ftype"] == "Q4_K - Medium"
    ids = list(docs)
    cfg = json.loads(old.CONFIG.read_bytes())
    gate = json.loads(old.DECISION_CONFIG.read_bytes())
    params = policy.load()
    t0 = time.monotonic()
    features = old.rank_scores(docs, queries, dv, qv)
    fused = old.fusion(features, cfg["weights"])
    prior = ranked(fused, ids)
    t1 = time.monotonic()
    index = Index(docs, dv)
    t2 = time.monotonic()
    scores = index.search(list(queries.values()), qv)
    logits = policy.score(scores, params)
    enhanced = ranked(logits, ids)
    t3 = time.monotonic()
    pg = search_by_vector(bodies, dv, qv)
    agreement = sum(a == b for a, b in zip(pg, ranked(scores["dense"], ids), strict=True))
    position = {k: i for i, k in enumerate(ids)}

    def task(item):
        i, (key, title) = item
        a, b = prior[i], enhanced[i]
        oa, ob = blind(title, docs, a), blind(title, docs, b)
        x = answer(docs, title, oa, cache)
        y = x if oa == ob else answer(docs, title, ob, cache)
        reply = x["reply"].strip()
        j = oa[old.OPTIONS.index(reply)] if reply in list(old.OPTIONS) else None
        first, second = position[a[0]], position[a[1]]
        f = dict(
            top=a[0],
            qwen=j,
            reply=reply,
            meta_top=float(features["meta"][i, first]),
            meta_model=float(features["meta"][i, position[j]]) if j else 0.0,
            margin=float(fused[i, first] - fused[i, second]),
            model_gap=float(fused[i, first] - fused[i, position[j]]) if j else 1e9,
        )
        selected, why = old.decide(f, gate)
        evidence = [float(logits[i, position[k]]) for k in ob]
        assert all(np.isfinite(evidence))
        pick, reason = policy.decide(evidence, y["reply"].strip(), params)
        return dict(
            id=key,
            v2=dict(rank=a, order=oa, selected=selected, reason=why, inputs=f, **x),
            v4=dict(
                rank=b,
                order=ob,
                selected=None if pick is None else ob[pick],
                reason=reason,
                logits=evidence,
                **y,
            ),
        )

    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(task, enumerate(queries.items())):
            rows.append(row)
            if len(rows) % 10 == 0:
                print(len(rows), "/", len(queries), "queries complete", flush=True)
    assert lock == freeze()
    calls = {r[k]["call"]: r[k]["elapsed_ms"] for r in rows for k in ("v2", "v4")}
    report = dict(
        lock_sha256=sha((HERE / "lock.json").read_bytes()),
        model=MODEL,
        meta=info,
        embedding="BAAI/bge-m3",
        pg_top5_agreement=agreement,
        vector_sha256={f: sha((folder / f).read_bytes()) for f in ["documents.npy", "queries.npy"]},
        times_seconds=dict(
            v2_rank=t1 - t0, build_index=t2 - t1, v4_rank=t3 - t2, wall=time.monotonic() - started
        ),
        unique_model_calls=len(calls),
        stats={m: scorecard(rows, m) for m in ("v2", "v4")},
        rows=rows,
    )
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["stats"])


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        with (HERE / "lock.json").open("x", newline="\n") as f:
            json.dump(freeze(), f, indent=2)
            f.write("\n")
    else:
        run(*map(Path, sys.argv[1:]))
