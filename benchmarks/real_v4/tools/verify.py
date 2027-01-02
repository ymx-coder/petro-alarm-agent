"""Reconstruct both choices and independently verify counts from the written ledger."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from archive import ROOT, policy
from run import blind, freeze, old
from split import load, sha


def interval(count, total):
    p = count / total
    z = 1.95996398454
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [
        round(100 * (p + z * z / (2 * total) + i * radius) / (1 + z * z / total), 2)
        for i in [-1, 1]
    ]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(report, src=None):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    lock = ROOT / "lock.json"
    require(
        sha(lock.read_bytes()) == report["lock_sha256"]
        and json.loads(lock.read_bytes()) == freeze(),
        "freeze",
    )
    pos, neg, corpus = (set(manifest[k]) for k in ["positive", "negative", "corpus"])
    require(
        len(pos) == len(neg) == 150 and len(corpus) == 898 and pos <= corpus and not neg & corpus,
        "split",
    )
    require(
        not set(json.loads((ROOT / "excluded.json").read_bytes())) & (corpus | neg), "prior overlap"
    )
    if src:
        docs, queries = load(src)
    rows = report["rows"]
    require(len(rows) == 300 and {r["id"] for r in rows} == pos | neg, "missing or duplicate ID")
    require(
        report["model"] == "Qwen3-8B" and report["embedding"] == "BAAI/bge-m3", "model identity"
    )
    require(
        report["meta"]["n_params"] == 8190735360 and report["meta"]["ftype"] == "Q4_K - Medium",
        "model metadata",
    )
    params = policy.load()
    old_cfg = json.loads(old.DECISION_CONFIG.read_bytes())
    calls = {}
    for label in ("v2", "v4"):
        correct = rejected = invalid = missed = top1 = top5 = 0
        for row in rows:
            q = row["id"]
            r = row[label]
            order = r["order"]
            require(
                len(order) == len(r["rank"]) == len(set(order)) == 5
                and set(order) == set(r["rank"]) <= corpus,
                "candidate set",
            )
            if src:
                require(blind(queries[q], docs, r["rank"]) == order, "display ordering")
                msg = old.prompt(queries[q], order, docs, "hybrid")
                require(sha(json.dumps(msg, ensure_ascii=False).encode()) == r["call"], "prompt")
            token = r["reply"].strip()
            values = (r["reply"], r["prompt_tokens"], r["output_tokens"], r["elapsed_ms"])
            require(
                calls.setdefault(r["call"], values) == values and r["prompt_tokens"] > 0,
                "call ledger",
            )
            good = token in tuple("ABCDEZ")
            if label == "v4":
                a = np.asarray(r["logits"])
                require(a.shape == (5,) and np.isfinite(a).all(), "invalid logits")
                logit_by_id = dict(zip(order, a.tolist(), strict=True))
                ranked_logits = [logit_by_id[doc_id] for doc_id in r["rank"]]
                require(
                    all(
                        ranked_logits[i] >= ranked_logits[i + 1]
                        for i in range(len(ranked_logits) - 1)
                    ),
                    "logit order",
                )
                ix, why = policy.decide(a, token, params)
                choice = order[ix] if ix is not None else None
            else:
                f = r["inputs"]
                require(f["top"] == r["rank"][0] and f["reply"] == token, "legacy input")
                require(
                    f["qwen"] == (order["ABCDE".index(token)] if token in tuple("ABCDE") else None),
                    "legacy vote",
                )
                choice, why = old.decide(f, old_cfg)
            require(r["selected"] == choice and r["reason"] == why, "decision mismatch")
            invalid += not good
            if q in pos:
                top1 += r["rank"][0] == q
                top5 += q in r["rank"]
                correct += good and choice == q
                missed += choice is None
            else:
                rejected += good and choice is None
        tally = dict(
            correct=correct,
            positive=len(pos),
            negative=len(neg),
            rejected=rejected,
            invalid=invalid,
            missed_positive=missed,
            top1=top1,
            top5=top5,
            both_85=(correct >= 128 and rejected >= 128),
        )
        require(tally == report["stats"][label], "incorrect aggregate")
        print(label, tally, interval(correct, len(pos)), interval(rejected, len(neg)))
    require(report["unique_model_calls"] == len(calls), "call count")
    print(len(calls), "distinct requests", hashlib.sha256(lock.read_bytes()).hexdigest())


if __name__ == "__main__":
    verify(
        json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]) if len(sys.argv) > 2 else None
    )
