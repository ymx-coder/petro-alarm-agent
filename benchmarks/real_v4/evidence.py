"""Corpus-fitted sparse index and identity-free pair evidence.

No incident ID, title from the index side, source ordering, or label enters the
features. Unmatched query terms count in the denominator even outside vocabulary.
"""

import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

TOKEN = re.compile(r"\w+", re.UNICODE)


def words(s):
    return TOKEN.findall(s.casefold())


def tokens(text):
    return [w for w in words(text) if len(w) > 1]


def pairs(text):
    t = words(text)
    return [a + " " + b for a, b in zip(t, t[1:], strict=False)]


def grams(text):
    t = " ".join(words(text))
    return [t[i : i + 3] for i in range(len(t) - 2)]


def topk(a, k):
    """Find the boundary in linear time, retaining source order in ties."""
    k = min(k, a.shape[1])
    if not k:
        raise ValueError("empty corpus")
    threshold = np.partition(a, a.shape[1] - k, axis=1)[:, -k, None]
    better = a > threshold
    tied = a == threshold
    take = k - better.sum(axis=1)
    # Enumerate equal boundary values only. Many postings have zero scores.
    i, j = np.nonzero(tied)
    counts = np.bincount(i, minlength=len(a))
    starts = np.cumsum(counts) - counts
    use = (np.arange(len(i)) - starts[i]) < take[i]
    better[i[use], j[use]] = True
    ids = np.nonzero(better)[1].reshape(len(a), k)
    val = np.take_along_axis(a, ids, axis=1)
    return np.take_along_axis(ids, np.argsort(-val, axis=1, kind="stable"), axis=1)


class Channel:
    def __init__(self, texts, analyzer):
        self.vectorizer = CountVectorizer(analyzer=analyzer, dtype=np.float32)
        mat = self.vectorizer.fit_transform(texts)
        length = np.asarray(mat.sum(axis=1)).ravel()
        df = np.bincount(mat.indices, minlength=mat.shape[1])
        self.idf = np.log((len(texts) + 1) / (df + 0.5)).astype("f")
        self.maximum = float(np.log((len(texts) + 1) / 0.5))
        weight = mat.copy()
        weight.data *= 2.2 / (
            weight.data + np.repeat(0.3 + 0.9 * length / max(length.mean(), 1), np.diff(mat.indptr))
        )
        self.bm = weight.T.tocsr()
        mat.data.fill(1)
        self.presence = mat.T.tocsr()
        self.cosine = normalize(mat.multiply(self.idf)).T.tocsr()

    def score(self, queries):
        # Fit once per corpus. Build query vectors using only the stored vocabulary.
        vec = self.vectorizer
        unique = [set(vec.analyzer(q)) for q in queries]
        mat = vec.transform(queries)
        mat.data.fill(1)
        counts = np.asarray(list(map(len, unique)))
        unknown = counts - np.diff(mat.indptr)
        weighted = mat.multiply(self.idf).tocsr()
        total = np.asarray(weighted.sum(axis=1)).ravel() + unknown * self.maximum
        cover = (weighted @ self.presence).toarray() / np.maximum(total[:, None], 1e-6)
        cosine = (normalize(weighted) @ self.cosine).toarray()
        return (weighted @ self.bm).toarray(), cover.astype("f"), cosine


class Index:
    def __init__(self, docs, dv):
        self.dv = dv
        self.ids = list(docs)
        self.docs = list(docs.values())
        full = [
            " ".join(row[k] for k in ("description", "location", "commodity", "open_date"))
            for row in self.docs
        ]
        locations = [row["location"] for row in self.docs]
        self.channels = [Channel(full, fn) for fn in (tokens, pairs, grams)]
        self.geo = Channel(locations, grams)
        self.body = Channel([r["description"] for r in self.docs], tokens)

    def search(self, titles, qv):
        # Split on the source's optional event / location separator; keep the
        # full title as a separate query even when the separator is absent.
        event = [q.partition(";")[0] for q in titles]
        place = [q.partition(";")[2].strip() or q for q in titles]
        features = {"dense": qv @ self.dv.T}
        for ch, channel in zip(("word", "pair", "char"), self.channels, strict=False):
            for metric, a in zip(("bm", "support", "cos"), channel.score(titles), strict=False):
                features[ch + "_" + metric] = a
        for metric, a in zip(("bm", "support", "cos"), self.geo.score(place), strict=False):
            features["place_" + metric] = a
        for metric, a in zip(("bm", "support", "cos"), self.body.score(event), strict=False):
            features["event_" + metric] = a
        # Combine independent retrieval channels without per-query z-score
        # inflation. All learned scoring uses absolute support as well.
        sources = ("dense", "word_bm", "pair_bm", "char_bm", "place_cos", "event_bm")
        rr = np.zeros_like(features["dense"])
        for name in sources:
            score = features[name]
            ix = topk(score, 32)
            ii = np.arange(len(titles))[:, None]
            rr[ii, ix] += (score[ii, ix] > 0) / (10 + np.arange(ix.shape[1]))
        features["rrf"] = rr
        return features


def shortlist(features, mask=None):
    """Join distinct routes for scoring; at most five documents go to Qwen."""
    n = len(features["dense"])
    ids = []
    for name in ("rrf", "dense", "word_bm", "char_bm", "pair_bm", "place_cos", "event_bm"):
        score = features[name]
        if mask is not None:
            score = score.copy()
            score[np.arange(n), mask] = -np.inf
        ids.append(topk(score, 8))
    merged = np.concatenate(ids, axis=1)
    return [np.unique(line) for line in merged]


def features_for(features, subset):
    query = np.repeat(np.arange(len(subset)), list(map(len, subset)))
    doc = np.concatenate(subset)
    values = np.stack([a[query, doc] for a in features.values()], axis=1)
    return values, query, doc
