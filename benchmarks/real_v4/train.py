"""Train on v1 only, calibrate on pre-existing *development* queries, never read test features."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from dev_data import corpus
from evidence import Index, features_for, shortlist
from incidents import vectors
from policy import score, transform
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from split import HERE, read


def fit(feat, train):
    subsets = shortlist(feat)
    X, q, d = features_for(feat, subsets)
    names = list(feat)[:-1]
    X = transform(X[:, :-1], names)
    use = train[q]
    scaler = StandardScaler().fit(X[use])
    y = q == d
    model = LogisticRegression(C=0.15, max_iter=500).fit(scaler.transform(X[use]), y[use])
    coeff = model.coef_[0] / scaler.scale_
    return dict(
        features=names,
        coefficients=coeff.tolist(),
        intercept=float(model.intercept_[0] - coeff @ scaler.mean_),
        training_queries=int(train.sum()),
        training_pairs=int(use.sum()),
        matches=int(y[use].sum()),
    )


def calibrate(dev, params, docs, queries, feats):
    ordered = list(docs)
    logit = score(feats, params)
    ranks = np.argsort(-logit, axis=1, kind="stable")
    qids = list(queries)
    gt = np.array([ordered.index(k) if k in docs else -1 for k in qids])
    pos = gt >= 0
    choices = json.loads((HERE / "dev_choices.json").read_bytes())
    assert [r["id"] for r in choices] == qids
    r = np.arange(len(choices))
    picked = np.array(
        [
            ordered.index(c["order"]["ABCDE".index(c["reply"])])
            if c["reply"] in list("ABCDE")
            else -1
            for c in choices
        ]
    )
    # Calibration uses only the blind choices collected for these five retrieved candidates.
    top = ranks[:, :5]
    for row, group in zip(choices, top, strict=True):
        assert set(row["order"]) == {ordered[x] for x in group}
    base = logit[r[:, None], top]
    votes = top == picked[:, None]
    abstain = (picked == -1)[:, None]

    def evaluate(idx, mask):
        return (int(((idx == gt) & pos & mask).sum()), int((~pos & ~mask).sum()))

    options = []
    for vote, cost in itertools.product([0, 0.25, 0.5, 1, 1.5, 2], [0, 0.5, 1, 2, 3]):
        evidence = base + vote * votes - cost * abstain
        winner = evidence.argmax(axis=1)
        idx = top[r, winner]
        value = evidence.max(axis=1)
        for threshold in np.arange(-5, 5.01, 0.125):
            correct, refused = evaluate(idx, value >= threshold)
            a, b = correct / pos.sum(), refused / (~pos).sum()
            # Balance both rates and prefer thresholds away from either tail.
            options.append(
                (min(a, b), a + b, -vote - cost, vote, cost, float(threshold), correct, refused)
            )
    best = max(o[:3] for o in options)
    ties = [o for o in options if o[:3] == best]
    selected = ties[len(ties) // 2]
    _, _, _, vote, cost, t, correct, refused = selected
    params.update(
        model_vote=vote,
        abstention_cost=cost,
        threshold=t,
        calibration=dict(
            correct=correct,
            refused=refused,
            positives=int(pos.sum()),
            negatives=int((~pos).sum()),
            top1=int((top[:, 0] == gt).sum()),
            top5=int((top == gt[:, None]).any(axis=1).sum()),
        ),
    )
    print(
        "dev",
        params["calibration"],
        vote,
        cost,
        t,
        "quantiles",
        np.percentile(base[pos, 0], [5, 10, 15, 50]),
        np.percentile(base[~pos, 0], [50, 85, 90, 95]),
    )
    return params


def run(src, root):
    docs, q = corpus(src)
    bodies = {k: r["description"] for k, r in docs.items()}
    dv = vectors(root / "vectors/documents.npy", bodies)
    qv = vectors(root / "v4/dev/queries.npy", q)
    feats = Index(docs, dv).search(list(q.values()), qv)
    dev = json.loads((HERE / "dev.json").read_bytes())
    train = np.array([i not in dev["positive"] for i in docs])
    params = fit(feats, train)
    rows = read(src)
    local = {i: rows[i] for i in dev["corpus"]}
    titles = {i: rows[i]["name"] for i in dev["positive"] + dev["negative"]}
    d = root / "v3-abstention/dev"
    old = dict(zip(docs, dv, strict=True))
    fresh = {i: r["description"] for i, r in local.items() if i not in docs}
    old.update(zip(fresh, vectors(d / "documents.npy", fresh), strict=True))
    dev_vectors = np.stack([old[i] for i in local])
    features = Index(local, dev_vectors).search(
        list(titles.values()), vectors(d / "queries.npy", titles)
    )
    return calibrate(dev, params, local, titles, features)


if __name__ == "__main__":
    params = run(Path(sys.argv[1]), Path(sys.argv[2]))
    with Path(sys.argv[3]).open("x") as f:
        json.dump(params, f, indent=2)
        f.write("\n")
