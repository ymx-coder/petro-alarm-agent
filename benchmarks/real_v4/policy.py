"""Learned absolute match evidence, followed by a calibrated Qwen vote."""

import json
from pathlib import Path

import numpy as np
from evidence import features_for, shortlist

HERE = Path(__file__).resolve().parent


def transform(x, names):
    x = x.astype(float)
    for j, name in enumerate(names):
        if name.endswith("_bm"):
            x[:, j] = np.log1p(x[:, j])
    return x


def score(features, params):
    # RRF forms a high-recall pool. Do not present ranks or label IDs to
    # the classifier: the best of five absent records can still be a bad match.
    subset = shortlist(features)
    vals, q, d = features_for(features, subset)
    assert list(features)[:-1] == params["features"]
    x = transform(vals[:, :-1], params["features"])
    logits = x @ np.array(params["coefficients"]) + params["intercept"]
    out = np.full(features["dense"].shape, -np.inf)
    out[q, d] = logits
    return out


def decide(logits, reply, params):
    if reply not in ("A", "B", "C", "D", "E", "Z"):
        return None, "invalid"
    support = np.array(logits, dtype=float)
    if reply == "Z":
        support -= params["abstention_cost"]
    else:
        support["ABCDE".index(reply)] += params["model_vote"]
    best = int(support.argmax())
    if support[best] < params["threshold"]:
        return None, "insufficient_support"
    return best, "agreement" if reply == "ABCDE"[best] else "independent_support"


def load():
    return json.loads((HERE / "weights.json").read_bytes())
