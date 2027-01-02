"""Reusable public archive service. Build the local index once and score each new query.

Uses a mathematically equivalent single-pass sparse/dense serving index:
- Single-pass document tokenization + vectorized uint64 trigram indexing (1 CSR transpose/channel).
- Fused complex64 CSR (bm + 1j * presence) computes BM25 and support in one traversal.
- Fused RRF + shortlist reuses top-8 directly from RRF's top-32 with exact tie-preserving top-k.
- Zero-SciPy posting-list bincount fast path for single-query (N=1) interactive lookups.
- Decision-invariant dispatch skips Qwen3-8B iff all 6 legal replies (A..E, Z) yield the same action.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import policy
from dev_data import corpus
from evidence import TOKEN
from incidents import choose, vectors
from run import blind, old

from petro_alarm_agent.adapters.embeddings import OpenAICompatibleEmbeddingClient

ROOT = Path(__file__).resolve().parents[1]


def invariant(logits, weights):
    """Returns (can_resolve, choice), with None as the abstention action.

    Compare the complete output alphabet, not a heuristic confidence shortcut.
    Even if an alternative gets a vote, and even if Qwen votes Z, the final
    document must stay the same. Any disagreement requires real inference.
    """
    choices = {policy.decide(logits, reply, weights)[0] for reply in "ABCDEZ"}
    return (True, choices.pop()) if len(choices) == 1 else (False, None)


def _topk_exact(a: np.ndarray, k: int) -> np.ndarray:
    """Linear-time exact tie-preserving top-k (stable ascending doc index on ties)."""
    _, n_cols = a.shape
    k = min(k, n_cols)
    if not k:
        raise ValueError("empty corpus")
    if k >= n_cols:
        return np.argsort(-a, axis=1, kind="stable")
    part = np.argpartition(-a, k - 1, axis=1)[:, :k]
    thr = np.take_along_axis(a, part, axis=1).min(axis=1)
    need_fix = ((a > thr[:, None]).sum(axis=1) + (a == thr[:, None]).sum(axis=1)) > k
    if need_fix.any():
        for r in np.flatnonzero(need_fix):
            row = a[r]
            t = thr[r]
            if t == 0.0 and (row >= 0.0).all():
                pos = np.flatnonzero(row > 0.0)
                zeros = np.flatnonzero(row[:k] == 0.0)[: k - len(pos)]
                part[r] = np.concatenate((pos, zeros))
            else:
                better = np.flatnonzero(row > t)
                tied = np.flatnonzero(row == t)[: k - len(better)]
                part[r] = np.concatenate((better, tied))
    part.sort(axis=1)
    vals = np.take_along_axis(a, part, axis=1)
    ord_k = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(part, ord_k, axis=1)


def _topk_1d_exact(row: np.ndarray, k: int) -> np.ndarray:
    """Single-row exact tie-preserving top-k."""
    n_cols = row.shape[0]
    k = min(k, n_cols)
    if not k:
        raise ValueError("empty corpus")
    if k >= n_cols:
        return np.argsort(-row, kind="stable")
    part = np.argpartition(-row, k - 1)[:k]
    thr = row[part].min()
    if thr == 0.0 and (row >= 0.0).all():
        pos = np.flatnonzero(row > 0.0)
        if len(pos) < k:
            zeros = np.flatnonzero(row[:k] == 0.0)[: k - len(pos)]
            part = np.concatenate((pos, zeros))
            part.sort()
            return part[np.argsort(-row[part], kind="stable")]
    if (row > thr).sum() + (row == thr).sum() > k:
        better = np.flatnonzero(row > thr)
        tied = np.flatnonzero(row == thr)[: k - len(better)]
        part = np.concatenate((better, tied))
    part.sort()
    return part[np.argsort(-row[part], kind="stable")]


def _finalize_channel(
    mat: csr_matrix, n_docs: int
) -> tuple[np.ndarray, float, np.ndarray, csr_matrix, csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Compute IDF, inverse doc norm, and single-transpose fused CSR + posting arrays."""
    n_terms = mat.shape[1]
    length = np.asarray(mat.sum(axis=1), dtype=np.float32).ravel()
    df = np.bincount(mat.indices, minlength=n_terms)
    idf = np.log((n_docs + 1.0) / (df + 0.5)).astype(np.float32)
    idf_sq = idf * idf
    maximum = float(np.log((n_docs + 1.0) / 0.5))

    row_nnz = np.diff(mat.indptr)
    empty = row_nnz == 0
    w_sq = np.ones(n_docs, dtype=np.float32)
    if len(mat.indices):
        # reduceat only receives non-empty row starts: a trailing empty row
        # points beyond the collected values and cannot be reduced.
        non_empty = ~empty
        if non_empty.any():
            w_sq[non_empty] = np.add.reduceat(idf_sq[mat.indices], mat.indptr[:-1][non_empty])
    inv_doc_norm = (1.0 / np.sqrt(np.maximum(w_sq, 1e-12))).astype(np.float32)
    if empty.any():
        inv_doc_norm[empty] = 0.0

    mean_len = max(float(length.mean()), 1.0)
    denom_doc = (0.3 + 0.9 * length / mean_len).astype(np.float32)
    bm_data = (mat.data * np.float32(2.2)) / (mat.data + np.repeat(denom_doc, row_nnz))

    bm_td = csr_matrix((bm_data.astype(np.float32), mat.indices, mat.indptr), shape=mat.shape).T.tocsr()
    c_data = np.empty(bm_td.nnz, dtype=np.complex64)
    c_data.real = bm_td.data
    c_data.imag = 1.0
    bm_pres_c64 = csr_matrix((c_data, bm_td.indices, bm_td.indptr), shape=bm_td.shape, dtype=np.complex64)
    pres_f32 = csr_matrix(
        (np.ones(bm_td.nnz, dtype=np.float32), bm_td.indices, bm_td.indptr),
        shape=bm_td.shape,
        dtype=np.float32,
    )
    return (
        idf,
        maximum,
        inv_doc_norm,
        bm_pres_c64,
        pres_f32,
        bm_td.indptr,
        bm_td.indices,
        bm_td.data,
    )


class _WordChannel:
    __slots__ = (
        "vocab",
        "idf",
        "maximum",
        "inv_doc_norm",
        "bm_pres_c64",
        "pres_f32",
        "indptr",
        "doc_ids",
        "bm_data",
        "n_docs",
    )

    def __init__(self, doc_counters: list[Counter], n_docs: int) -> None:
        self.n_docs = n_docs
        vocab: dict[str, int] = {}
        get = vocab.get
        indptr = [0]
        indices: list[int] = []
        data: list[int] = []
        for counts in doc_counters:
            if counts:
                for term, cnt in counts.items():
                    cid = get(term)
                    if cid is None:
                        cid = len(vocab)
                        vocab[term] = cid
                    indices.append(cid)
                    data.append(cnt)
            indptr.append(len(indices))
        mat = csr_matrix(
            (
                np.asarray(data, dtype=np.float32),
                np.asarray(indices, dtype=np.int32),
                np.asarray(indptr, dtype=np.int32),
            ),
            shape=(n_docs, len(vocab)),
            dtype=np.float32,
        )
        self.vocab = vocab
        (
            self.idf,
            self.maximum,
            self.inv_doc_norm,
            self.bm_pres_c64,
            self.pres_f32,
            self.indptr,
            self.doc_ids,
            self.bm_data,
        ) = _finalize_channel(mat, n_docs)

    def score_batch(self, term_sets: list[set[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_q = len(term_sets)
        get = self.vocab.get
        idf = self.idf
        maximum = self.maximum
        indptr = [0]
        indices: list[int] = []
        w1: list[float] = []
        w2: list[float] = []
        totals = np.empty(n_q, dtype=np.float32)
        inv_norms = np.empty(n_q, dtype=np.float32)
        for qi, tset in enumerate(term_sets):
            unknown = 0
            s = 0.0
            sq = 0.0
            for t in tset:
                cid = get(t)
                if cid is None:
                    unknown += 1
                else:
                    wt = float(idf[cid])
                    indices.append(cid)
                    w1.append(wt)
                    w2.append(wt * wt)
                    s += wt
                    sq += wt * wt
            indptr.append(len(indices))
            totals[qi] = max(s + unknown * maximum, 1e-6)
            inv_norms[qi] = (1.0 / np.sqrt(sq)) if sq > 0.0 else 0.0
        idx_arr = np.asarray(indices, dtype=np.int32)
        ptr_arr = np.asarray(indptr, dtype=np.int32)
        shape = (n_q, len(self.vocab))
        q1_c = csr_matrix(
            (np.asarray(w1, dtype=np.complex64), idx_arr, ptr_arr),
            shape=shape,
            dtype=np.complex64,
        )
        q2_f = csr_matrix(
            (np.asarray(w2, dtype=np.float32), idx_arr, ptr_arr),
            shape=shape,
            dtype=np.float32,
        )
        bp = (q1_c @ self.bm_pres_c64).toarray()
        bm = bp.real
        sup = bp.imag / totals[:, None]
        cos = (q2_f @ self.pres_f32).toarray() * inv_norms[:, None] * self.inv_doc_norm[None, :]
        return bm, sup, cos

    def score_single(self, tset: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        get = self.vocab.get
        cids_list: list[int] = []
        unknown = 0
        for t in tset:
            cid = get(t)
            if cid is None:
                unknown += 1
            else:
                cids_list.append(cid)
        return _accumulate_single(
            np.asarray(cids_list, dtype=np.int32),
            unknown,
            self.idf,
            self.maximum,
            self.inv_doc_norm,
            self.indptr,
            self.doc_ids,
            self.bm_data,
            self.n_docs,
        )


class _TrigramChannel:
    """Vectorized uint64-packed 3-char trigram channel (exact Unicode bijection)."""

    __slots__ = (
        "uniq_keys",
        "idf",
        "maximum",
        "inv_doc_norm",
        "bm_pres_c64",
        "pres_f32",
        "indptr",
        "doc_ids",
        "bm_data",
        "n_docs",
    )

    def __init__(self, joined_texts: list[str], n_docs: int) -> None:
        self.n_docs = n_docs
        keys_parts = []
        docs_parts = []
        for di, s in enumerate(joined_texts):
            n = len(s)
            if n < 3:
                continue
            arr = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
            keys_parts.append((arr[:-2] << np.uint64(42)) | (arr[1:-1] << np.uint64(21)) | arr[2:])
            docs_parts.append(np.full(n - 2, di, dtype=np.int32))
        if keys_parts:
            all_keys = np.concatenate(keys_parts)
            all_docs = np.concatenate(docs_parts)
            uniq_keys, inv = np.unique(all_keys, return_inverse=True)
            mat = csr_matrix(
                (np.ones(len(all_docs), dtype=np.float32), (all_docs, inv.astype(np.int32))),
                shape=(n_docs, len(uniq_keys)),
                dtype=np.float32,
            )
            mat.sum_duplicates()
        else:
            uniq_keys = np.empty(0, dtype=np.uint64)
            mat = csr_matrix((n_docs, 0), dtype=np.float32)

        self.uniq_keys = uniq_keys
        (
            self.idf,
            self.maximum,
            self.inv_doc_norm,
            self.bm_pres_c64,
            self.pres_f32,
            self.indptr,
            self.doc_ids,
            self.bm_data,
        ) = _finalize_channel(mat, n_docs)

    def score_batch(self, joined_queries: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_q = len(joined_queries)
        uniq_keys = self.uniq_keys
        n_vocab = len(uniq_keys)
        idf = self.idf
        maximum = self.maximum

        # Concatenate all unique per-query trigrams and run ONE vectorized np.searchsorted!
        q_keys_list: list[np.ndarray] = []
        q_counts = np.zeros(n_q, dtype=np.int32)
        for qi, s in enumerate(joined_queries):
            if len(s) < 3:
                continue
            arr = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
            k = np.unique((arr[:-2] << np.uint64(42)) | (arr[1:-1] << np.uint64(21)) | arr[2:])
            q_keys_list.append(k)
            q_counts[qi] = len(k)

        if not q_keys_list or not n_vocab:
            z = np.zeros((n_q, self.n_docs), dtype=np.float32)
            return z, z, z

        flat_keys = np.concatenate(q_keys_list)
        flat_q = np.repeat(np.arange(n_q, dtype=np.int32), q_counts)
        pos = np.searchsorted(uniq_keys, flat_keys)
        in_r = pos < n_vocab
        hit = np.zeros(len(flat_keys), dtype=bool)
        hit[in_r] = uniq_keys[pos[in_r]] == flat_keys[in_r]

        hit_q = flat_q[hit]
        cids = pos[hit].astype(np.int32)
        wt = idf[cids]
        wt2 = wt * wt

        hit_counts = np.bincount(hit_q, minlength=n_q)
        unknown = q_counts - hit_counts
        sum_w = np.bincount(hit_q, weights=wt, minlength=n_q).astype(np.float32)
        sum_w2 = np.bincount(hit_q, weights=wt2, minlength=n_q).astype(np.float32)
        totals = np.maximum(sum_w + unknown * maximum, np.float32(1e-6))
        inv_norms = np.where(sum_w2 > 0.0, 1.0 / np.sqrt(np.maximum(sum_w2, 1e-12)), 0.0).astype(
            np.float32
        )

        ptr = np.empty(n_q + 1, dtype=np.int32)
        ptr[0] = 0
        np.cumsum(hit_counts, out=ptr[1:])
        shape = (n_q, n_vocab)
        q1_c = csr_matrix((wt.astype(np.complex64), cids, ptr), shape=shape, dtype=np.complex64)
        q2_f = csr_matrix((wt2, cids, ptr), shape=shape, dtype=np.float32)
        bp = (q1_c @ self.bm_pres_c64).toarray()
        bm = bp.real
        sup = bp.imag / totals[:, None]
        cos = (q2_f @ self.pres_f32).toarray() * inv_norms[:, None] * self.inv_doc_norm[None, :]
        return bm, sup, cos

    def score_single(self, joined_query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(joined_query) < 3 or not len(self.uniq_keys):
            z = np.zeros(self.n_docs, dtype=np.float32)
            return z, z, z
        arr = np.frombuffer(joined_query.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
        k = np.unique((arr[:-2] << np.uint64(42)) | (arr[1:-1] << np.uint64(21)) | arr[2:])
        pos = np.searchsorted(self.uniq_keys, k)
        in_r = pos < len(self.uniq_keys)
        hit = np.zeros(len(k), dtype=bool)
        hit[in_r] = self.uniq_keys[pos[in_r]] == k[in_r]
        cids = pos[hit].astype(np.int32)
        unknown = len(k) - len(cids)
        return _accumulate_single(
            cids,
            unknown,
            self.idf,
            self.maximum,
            self.inv_doc_norm,
            self.indptr,
            self.doc_ids,
            self.bm_data,
            self.n_docs,
        )


def _accumulate_single(
    cids: np.ndarray,
    unknown: int,
    idf: np.ndarray,
    maximum: float,
    inv_doc_norm: np.ndarray,
    indptr: np.ndarray,
    doc_ids: np.ndarray,
    bm_data: np.ndarray,
    n_docs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not len(cids):
        z = np.zeros(n_docs, dtype=np.float32)
        return z, z, z
    wt = idf[cids]
    wt2 = wt * wt
    total = max(float(wt.sum()) + unknown * maximum, 1e-6)
    sq = float(wt2.sum())
    inv_norm = (1.0 / np.sqrt(sq)) if sq > 0.0 else 0.0
    p0s = indptr[cids]
    p1s = indptr[cids + 1]
    lens = p1s - p0s
    d_slices = [doc_ids[a:b] for a, b in zip(p0s, p1s, strict=False) if b > a]
    if not d_slices:
        z = np.zeros(n_docs, dtype=np.float32)
        return z, z, z
    all_d = np.concatenate(d_slices)
    all_bm = np.concatenate([bm_data[a:b] for a, b in zip(p0s, p1s, strict=False) if b > a])
    rep_w1 = np.repeat(wt, lens)
    rep_w2 = np.repeat(wt2, lens)
    bm = np.bincount(all_d, weights=all_bm * rep_w1, minlength=n_docs).astype(np.float32)
    sup = (np.bincount(all_d, weights=rep_w1, minlength=n_docs) / total).astype(np.float32)
    cos = (
        np.bincount(all_d, weights=rep_w2, minlength=n_docs) * inv_norm * inv_doc_norm
    ).astype(np.float32)
    return bm, sup, cos


class FastIndex:
    """Mathematically equivalent fast serving index for Archive."""

    def __init__(self, docs: dict, dv: np.ndarray, weights: dict) -> None:
        if not docs:
            raise ValueError("empty corpus")
        self.ids = list(docs)
        self.docs = list(docs.values())
        self.n_docs = len(self.docs)
        self.dv_t = np.ascontiguousarray(dv.T, dtype=np.float32)
        self.coef = np.asarray(weights["coefficients"], dtype=np.float64)
        self.intercept = float(weights["intercept"])

        full_joined: list[str] = []
        loc_joined: list[str] = []
        word_c: list[Counter] = []
        pair_c: list[Counter] = []
        event_c: list[Counter] = []
        findall = TOKEN.findall
        for row in self.docs:
            dw = findall(row["description"].casefold())
            lw = findall(row["location"].casefold())
            cw = findall(row["commodity"].casefold())
            tw = findall(row["open_date"].casefold())
            fw = dw + lw + cw + tw
            full_joined.append(" ".join(fw))
            loc_joined.append(" ".join(lw))
            word_c.append(Counter(w for w in fw if len(w) > 1))
            pair_c.append(Counter(f"{a} {b}" for a, b in zip(fw, fw[1:], strict=False)))
            event_c.append(Counter(w for w in dw if len(w) > 1))

        self.word = _WordChannel(word_c, self.n_docs)
        self.pair = _WordChannel(pair_c, self.n_docs)
        self.char = _TrigramChannel(full_joined, self.n_docs)
        self.place = _TrigramChannel(loc_joined, self.n_docs)
        self.event = _WordChannel(event_c, self.n_docs)
        self._rrf_w = (1.0 / (10.0 + np.arange(32, dtype=np.float32))).astype(np.float32)

    def score_top5(self, titles: list[str], qv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_q = len(titles)
        qv32 = np.ascontiguousarray(qv, dtype=np.float32)
        dense = qv32 @ self.dv_t

        w_sets: list[set[str]] = []
        p_sets: list[set[str]] = []
        c_strs: list[str] = []
        pl_strs: list[str] = []
        ev_sets: list[set[str]] = []
        findall = TOKEN.findall
        for t in titles:
            ev_s, sep, pl_s = t.partition(";")
            fw = findall(t.casefold())
            if sep:
                ew = findall(ev_s.casefold())
                ps_ = pl_s.strip()
                pw = findall(ps_.casefold()) if ps_ else fw
            else:
                ew, pw = fw, fw
            ws = {x for x in fw if len(x) > 1}
            w_sets.append(ws)
            p_sets.append({f"{a} {b}" for a, b in zip(fw, fw[1:], strict=False)})
            fj = " ".join(fw)
            c_strs.append(fj)
            pl_strs.append(fj if pw is fw else " ".join(pw))
            ev_sets.append(ws if ew is fw else {x for x in ew if len(x) > 1})

        k_out = min(5, self.n_docs)
        if n_q == 1:
            d0 = dense[0]
            wb, wsu, wc = self.word.score_single(w_sets[0])
            pb, psu, pc = self.pair.score_single(p_sets[0])
            cb, csu, cc = self.char.score_single(c_strs[0])
            plb, plsu, plc = self.place.score_single(pl_strs[0])
            eb, esu, ec = self.event.score_single(ev_sets[0])

            rr = np.zeros(self.n_docs, dtype=np.float32)
            w32 = self._rrf_w
            short = []
            for sc in (d0, wb, pb, cb, plc, eb):
                ix = _topk_1d_exact(sc, 32)
                rr[ix] += (sc[ix] > 0) * w32[: len(ix)]
                short.append(ix[: min(8, len(ix))])
            sub = np.unique(np.concatenate((_topk_1d_exact(rr, 8), *short)))

            x = np.empty((len(sub), 16), dtype=np.float64)
            x[:, 0] = d0[sub]
            x[:, 1] = np.log1p(wb[sub])
            x[:, 2] = wsu[sub]
            x[:, 3] = wc[sub]
            x[:, 4] = np.log1p(pb[sub])
            x[:, 5] = psu[sub]
            x[:, 6] = pc[sub]
            x[:, 7] = np.log1p(cb[sub])
            x[:, 8] = csu[sub]
            x[:, 9] = cc[sub]
            x[:, 10] = np.log1p(plb[sub])
            x[:, 11] = plsu[sub]
            x[:, 12] = plc[sub]
            x[:, 13] = np.log1p(eb[sub])
            x[:, 14] = esu[sub]
            x[:, 15] = ec[sub]
            lg = x @ self.coef + self.intercept
            ord5 = np.argsort(-lg, kind="stable")[:k_out]
            return sub[ord5][None, :], lg[ord5][None, :]

        wb, wsu, wc = self.word.score_batch(w_sets)
        pb, psu, pc = self.pair.score_batch(p_sets)
        cb, csu, cc = self.char.score_batch(c_strs)
        plb, plsu, plc = self.place.score_batch(pl_strs)
        eb, esu, ec = self.event.score_batch(ev_sets)

        rr = np.zeros((n_q, self.n_docs), dtype=np.float32)
        ii = np.arange(n_q)[:, None]
        w32 = self._rrf_w
        short_parts = []
        for sc in (dense, wb, pb, cb, plc, eb):
            ix = _topk_exact(sc, 32)
            rr[ii, ix] += (sc[ii, ix] > 0) * w32[: ix.shape[1]]
            short_parts.append(ix[:, : min(8, ix.shape[1])])
        rr8 = _topk_exact(rr, 8)
        merged = np.concatenate((rr8, *short_parts), axis=1)
        subset = [np.unique(line) for line in merged]

        lengths = [len(s) for s in subset]
        q_idx = np.repeat(np.arange(n_q, dtype=np.int32), lengths)
        d_idx = np.concatenate(subset)

        x = np.empty((len(q_idx), 16), dtype=np.float64)
        x[:, 0] = dense[q_idx, d_idx]
        x[:, 1] = np.log1p(wb[q_idx, d_idx])
        x[:, 2] = wsu[q_idx, d_idx]
        x[:, 3] = wc[q_idx, d_idx]
        x[:, 4] = np.log1p(pb[q_idx, d_idx])
        x[:, 5] = psu[q_idx, d_idx]
        x[:, 6] = pc[q_idx, d_idx]
        x[:, 7] = np.log1p(cb[q_idx, d_idx])
        x[:, 8] = csu[q_idx, d_idx]
        x[:, 9] = cc[q_idx, d_idx]
        x[:, 10] = np.log1p(plb[q_idx, d_idx])
        x[:, 11] = plsu[q_idx, d_idx]
        x[:, 12] = plc[q_idx, d_idx]
        x[:, 13] = np.log1p(eb[q_idx, d_idx])
        x[:, 14] = esu[q_idx, d_idx]
        x[:, 15] = ec[q_idx, d_idx]

        logits_flat = x @ self.coef + self.intercept
        top5_ids = np.empty((n_q, k_out), dtype=np.int32)
        top5_logits = np.empty((n_q, k_out), dtype=np.float64)
        offset = 0
        for qi, ln in enumerate(lengths):
            sub_docs = subset[qi]
            sub_sc = logits_flat[offset : offset + ln]
            offset += ln
            ord5 = np.argsort(-sub_sc, kind="stable")[:k_out]
            top5_ids[qi] = sub_docs[ord5]
            top5_logits[qi] = sub_sc[ord5]
        return top5_ids, top5_logits


class Archive:
    def __init__(self, docs, embeddings):
        self.docs = docs
        self.weights = policy.load()
        self.index = FastIndex(docs, embeddings, self.weights)
        self.position = {k: n for n, k in enumerate(docs)}
        self._embed_client: OpenAICompatibleEmbeddingClient | None = None

    def _get_embed_client(self) -> OpenAICompatibleEmbeddingClient:
        if self._embed_client is None:
            self._embed_client = OpenAICompatibleEmbeddingClient(
                base_url=os.environ["EMBEDDING_BASE_URL"],
                api_key="",
                model="BAAI/bge-m3",
                dimension=1024,
                strict=True,
                max_retries=0,
                timeout_seconds=180,
            )
        return self._embed_client

    def prepare(self, titles, qv):
        if len(titles) != len(qv) or not titles or any(not title.strip() for title in titles):
            raise ValueError("Provide nonempty titles with aligned vectors")
        if qv.shape != (len(titles), 1024) or not np.allclose(
            np.linalg.norm(qv, axis=1), 1, atol=1e-4
        ):
            raise ValueError("Expected normalized BGE-M3 embeddings")
        top5_ids, top5_logits = self.index.score_top5(titles, qv)
        ids = self.index.ids
        for row, title in enumerate(titles):
            ranked = [ids[int(j)] for j in top5_ids[row]]
            logit_by_id = {
                ids[int(j)]: float(val)
                for j, val in zip(top5_ids[row], top5_logits[row], strict=True)
            }
            order = blind(title, self.docs, ranked)
            evidence = [logit_by_id[k] for k in order]
            if len(evidence) != 5 or not np.isfinite(evidence).all():
                raise ValueError("Missing or invalid candidates")
            yield title, order, evidence

    def resolve(self, item, *, force_model=False):
        title, order, logits = item
        settled, choice = invariant(logits, self.weights)
        reply = None
        if not settled or force_model:
            model = choose(old.prompt(title, order, self.docs, "hybrid"))
            reply = model["reply"].strip()
            choice, reason = policy.decide(logits, reply, self.weights)
            if reason == "invalid":
                raise ValueError("Model reply outside the decision alphabet")
        key = order[choice] if choice is not None else None
        return {
            "selected": key,
            "url": f"https://incidentnews.noaa.gov/incident/{key}" if key else None,
            "status": "selected" if key else "insufficient_evidence",
            "model_reply": reply,
            "invariant": settled,
        }

    def lookup(self, titles, *, force_model=False, max_workers: int = 2):
        if not titles or any(not isinstance(title, str) or not title.strip() for title in titles):
            raise ValueError("Provide nonempty titles")
        qv = np.asarray(self._get_embed_client().embed_texts(titles), dtype=np.float32)
        items = list(self.prepare(titles, qv))
        if len(items) == 1 or max_workers <= 1:
            return [self.resolve(item, force_model=force_model) for item in items]
        with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
            return list(pool.map(lambda it: self.resolve(it, force_model=force_model), items))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("title", nargs="+")
    p.add_argument("--force-model", action="store_true")
    args = p.parse_args()
    docs, _ = corpus(args.csv)
    matrix = vectors(
        args.directory / "documents.npy", {k: r["description"] for k, r in docs.items()}
    )
    print(
        json.dumps(Archive(docs, matrix).lookup(args.title, force_model=args.force_model), indent=2)
    )
