"""Independent real-model evidence retrieval, then dev-only abstention calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "real_v2"
sys.path[:0] = [str(V2), str(HERE.parent / "real_v1")]
from compare_extra import extended_rank_scores
from decision import decide
from development import fusion, ranks
from evaluate import prompt
from incidents import MODEL, OPTIONS, choose, vectors
from manifest import load, sha
from noaa import load as old_load

CONFIG = HERE / "calibration.json"
FEATURES = (
    "dense", "meta", "meta_char", "cover", "cover_bi", "location",
    "bm25_log", "bm25_bi_log", "fused_margin", "dense_margin",
    "rank_inverse", "qwen_pick", "qwen_refused",
)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, result):
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_features(scores, fused, i, j, rank, pick, reply):
    # Absolute lexical and embedding support complement relative rank margins.
    margins = []
    for source in (fused, scores["dense"]):
        others = source[i].copy()
        others[j] = -np.inf
        margins.append(float(source[i, j] - others.max()))
    result = [float(scores[k][i, j]) for k in FEATURES[:6]]
    result += [float(np.log1p(scores[k][i, j])) for k in ("bm25", "bm25_bi")]
    result += margins + [1.0 / rank, float(pick), float(reply == "Z")]
    if len(result) != len(FEATURES) or not np.isfinite(result).all():
        raise ValueError("Nonfinite or misaligned features")
    return result


def read_documents(csv, docs, directory, old, split):
    body = {k: r["description"] for k, r in docs.items()}
    full = np.load(directory / "full_documents.npy", allow_pickle=False)
    if split == "test":
        expected = vectors(directory / "documents.npy", body)
    else:
        prior, _ = old_load(csv)
        reused = set(read(HERE / "manifest.json")["dev"]["reused_v1"])
        prior_matrix = vectors(old / "documents.npy", prior)
        new = {k: v for k, v in body.items() if k not in reused}
        new_matrix = vectors(directory / "documents.npy", new)
        by_id = dict(zip(prior, prior_matrix, strict=True))
        by_id.update(zip(new, new_matrix, strict=True))
        expected = np.array([by_id[k] for k in body])
    if full.shape != (len(docs), 1024) or not np.array_equal(full, expected):
        raise ValueError("Document vectors not aligned to frozen source rows")
    return full


def summary(rows, key):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    valid = lambda r: r["reply"].strip() in set(OPTIONS + "Z")
    return {
        "positive": len(pos), "positive_correct": sum(r[key] == r["id"] for r in pos),
        "positive_wrong": sum(r[key] is not None and r[key] != r["id"] for r in pos),
        "positive_abstained": sum(r[key] is None for r in pos),
        "negative": len(neg), "negative_refused": sum(r[key] is None and valid(r) for r in neg),
        "negative_false_accept": sum(r[key] is not None for r in neg),
        "invalid_model": sum(not valid(r) for r in rows),
        "positive_top1": sum(r["rank"][0] == r["id"] for r in pos),
        "positive_top5": sum(r["id"] in r["rank"] for r in pos),
        "mean_model_ms": round(sum(r["elapsed_ms"] for r in rows) / len(rows), 1),
    }


def evaluate(csv, old, directory, output, split):
    if output.exists():
        raise FileExistsError(output)
    if split == "test" and not CONFIG.exists():
        raise ValueError("Freeze development calibration before any test model calls")
    cfg = read(CONFIG) if split == "test" else None
    if cfg and cfg["manifest_sha256"] != fingerprint(HERE / "manifest.json"):
        raise ValueError("Calibration manifest changed")
    docs, queries, positives = load(csv, split)
    dv = read_documents(csv, docs, directory, old, split)
    qv = vectors(directory / "queries.npy", queries)
    started = time.monotonic()
    scores = extended_rank_scores(docs, queries, dv, qv)
    fused = fusion(scores, read(V2 / "rank_config.json")["weights"])
    ids = list(docs)
    index = {k: i for i, k in enumerate(ids)}
    ranking = ranks(fused, ids)
    ranking_seconds = time.monotonic() - started
    result = httpx.get(os.environ["LLM_BASE_URL"].rstrip("/") + "/models", timeout=60, trust_env=False)
    result.raise_for_status()
    metadata = next(m["meta"] for m in result.json()["data"] if m["id"] == MODEL)
    if metadata["n_params"] != 8190735360 or metadata["ftype"] != "Q4_K - Medium":
        raise ValueError("Expected genuine Qwen3-8B GGUF Q4_K_M")
    cache = output.with_suffix(".calls")
    cache.mkdir(exist_ok=True)
    old_policy = read(V2 / "decision_config.json")

    def one(task):
        i, (key, title) = task
        top = ranking[i]
        order = sorted(top, key=lambda k: sha(title + "\n" + docs[k]["description"]))
        messages = prompt(title, order, docs, "hybrid")
        hashkey = sha(json.dumps(messages, ensure_ascii=False) + fingerprint(Path(__file__)))
        path = cache / (hashkey + ".json")
        if not path.exists():
            outcome = choose(messages)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(outcome), encoding="utf-8")
            tmp.replace(path)
        outcome = read(path)
        reply = outcome["reply"].strip()
        pick = order[OPTIONS.index(reply)] if len(reply) == 1 and reply in OPTIONS else None
        a, b = index[top[0]], index[top[1]]
        j = index[pick] if pick is not None else None
        old_features = {
            "top": top[0], "qwen": pick, "reply": reply,
            "meta_top": float(scores["meta"][i, a]),
            "meta_model": float(scores["meta"][i, j]) if j is not None else 0,
            "margin": float(fused[i, a] - fused[i, b]),
            "model_gap": float(fused[i, a] - fused[i, j]) if j is not None else 1e9,
        }
        selected, reason = decide(old_features, old_policy)
        row = {
            "id": key, "positive": key in positives, "rank": top, "order": order,
            "qwen": pick, "v2": selected, "v2_reason": reason, **outcome,
            "candidates": [{"id": k, "features": candidate_features(scores, fused, i, index[k], r, k == pick, reply)}
                           for r, k in enumerate(top, 1)],
        }
        if cfg:
            row["scores_v3"] = scores_for(row, cfg)
            row["v3"] = select(row, row["scores_v3"], cfg["strategy"], cfg["threshold"])
        return row

    rows = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(one, enumerate(queries.items())):
            rows.append(row)
            if len(rows) % 10 == 0:
                print(split, len(rows), "/", len(queries), flush=True)
    report = {
        "split": split, "model": MODEL, "model_meta": metadata, "embedding": "BAAI/bge-m3",
        "manifest_sha256": fingerprint(HERE / "manifest.json"), "runner_sha256": fingerprint(Path(__file__)),
        "rank_config_sha256": fingerprint(V2 / "rank_config.json"),
        "v2_decision_sha256": fingerprint(V2 / "decision_config.json"),
        "v3_calibration_sha256": fingerprint(CONFIG) if cfg else None,
        "vectors_sha256": {n: fingerprint(directory / n) for n in ("full_documents.npy", "queries.npy")},
        "features": FEATURES, "summary": {key: summary(rows, key) for key in (["v2", "v3"] if cfg else ["v2"])},
        "ranking_seconds": round(ranking_seconds, 3), "model_loop_seconds": round(time.monotonic() - started, 3),
        "rows": rows,
    }
    save(output, report)
    print(report["summary"], flush=True)


def training_data(rows):
    values, labels = [], []
    for row in rows:
        for c in row["candidates"]:
            values.append(c["features"])
            labels.append(int(row["positive"] and c["id"] == row["id"]))
    return np.asarray(values), np.asarray(labels)


def fit(rows):
    x, y = training_data(rows)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.25, class_weight="balanced", solver="lbfgs", max_iter=500).fit(scaler.transform(x), y)
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def scores_for(row, cfg):
    z = (np.array([c["features"] for c in row["candidates"]]) - cfg["mean"]) / cfg["scale"]
    s = (z @ cfg["coef"]) + cfg["intercept"]
    return [float(v) for v in 1 / (1 + np.exp(-np.clip(s, -50, 50)))]


def select(row, scores, strategy, threshold):
    if row["reply"].strip() not in set(OPTIONS + "Z"):
        return None
    if strategy == "baseline":
        return row["v2"]
    eligible = {"base_gate": {row["v2"]}, "top_or_model": {row["rank"][0], row["qwen"]},
                "all_top5": set(row["rank"])}[strategy]
    options = [(s, -i, k) for i, (s, k) in enumerate(zip(scores, row["rank"], strict=True)) if k in eligible]
    if not options:
        return None
    confidence, _, candidate = max(options)
    return candidate if confidence >= threshold else None


def calibrate(path):
    data = read(path)
    if data["split"] != "dev" or data["manifest_sha256"] != fingerprint(HERE / "manifest.json"):
        raise ValueError("Use only frozen development report")
    rows = data["rows"]
    expected = read(HERE / "manifest.json")["dev"]
    if [r["id"] for r in rows] != expected["positive"] + expected["negative"]:
        raise ValueError("Development cohort mismatch")
    label = [r["positive"] for r in rows]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=20270101)
    oof = [None] * len(rows)
    for train, test in cv.split(np.zeros(len(rows)), label):
        fitted = fit([rows[i] for i in train])
        for i in test:
            oof[i] = scores_for(rows[i], fitted)
    base = summary(rows, "v2")
    # Retain baseline development true-positive count and negative refusal count.
    # If no alternative improves either, keep baseline rather than lower standards.
    best = (base["negative_refused"], base["positive_correct"], 0.0, "baseline")
    for strategy in ("base_gate", "top_or_model", "all_top5"):
        thresholds = sorted({0.0, 1.0, *(score for seq in oof for score in seq)})
        for threshold in thresholds:
            pred = [select(r, s, strategy, threshold) for r, s in zip(rows, oof, strict=True)]
            correct = sum(r["positive"] and v == r["id"] for r, v in zip(rows, pred, strict=True))
            refused = sum(not r["positive"] and v is None and r["reply"].strip() in set(OPTIONS + "Z") for r, v in zip(rows, pred, strict=True))
            if correct < base["positive_correct"] or refused < base["negative_refused"]:
                continue
            value = refused, correct, threshold, strategy
            if value > best:
                best = value
    refused, correct, threshold, strategy = best
    cfg = {
        "manifest_sha256": data["manifest_sha256"], "development_report_sha256": fingerprint(path),
        "runner_sha256": fingerprint(Path(__file__)), "features": FEATURES,
        "strategy": strategy, "threshold": threshold, "development_qwen_calls": len(rows),
        "development_baseline": base, "development_oof": {"positive_correct": correct, "negative_refused": refused},
        "selection": "5-fold stratified query-level OOF logistic confidence; maximize rejection with no drop in baseline positive correctness or baseline refusal; fixed C=.25; no test outcomes used",
        **fit(rows),
    }
    save(CONFIG, cfg)
    print({k: cfg[k] for k in ("strategy", "threshold", "development_baseline", "development_oof")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("csv", type=Path)
    e.add_argument("old", type=Path)
    e.add_argument("directory", type=Path)
    e.add_argument("output", type=Path)
    e.add_argument("split", choices=("dev", "test"))
    c = sub.add_parser("calibrate")
    c.add_argument("report", type=Path)
    a = p.parse_args()
    if a.cmd == "calibrate":
        calibrate(a.report)
    else:
        evaluate(a.csv, a.old, a.directory, a.output, a.split)
