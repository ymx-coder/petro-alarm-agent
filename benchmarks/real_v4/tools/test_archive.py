"""Equivalence and edge-case tests for FastIndex / Archive vs frozen evidence.Index."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR.parent))
sys.path.insert(0, str(TOOLS_DIR))

import policy  # noqa: E402
from archive import Archive, _finalize_channel, _topk_1d_exact, _topk_exact, invariant  # noqa: E402
from evidence import Index, topk  # noqa: E402
from run import blind  # noqa: E402


class ArchiveFastPathContract(unittest.TestCase):
    def test_channel_norm_handles_empty_rows_at_any_position(self):
        for rows in (
            [[0, 0], [1, 2], [0, 0], [1, 0], [0, 0]],
            [[0, 0], [0, 0]],
            [[1, 1], [2, 0]],
        ):
            dense = np.asarray(rows, dtype=np.float32)
            idf, _, norm, *_ = _finalize_channel(csr_matrix(dense), len(rows))
            expected = np.asarray([
                1.0 / np.sqrt(np.sum(idf[row != 0] ** 2)) if np.any(row) else 0.0
                for row in dense
            ])
            np.testing.assert_allclose(norm, expected, rtol=1e-6)

    def test_topk_exact_matches_stable_argsort_on_ties_and_negatives(self):
        rng = np.random.default_rng(2027)
        for n in (1, 5, 16, 128):
            a = rng.integers(-3, 4, size=(40, n)).astype(np.float32)
            a[a == 0] = 0.0
            for k in (1, 5, 8, 32):
                expected = np.argsort(-a, axis=1, kind="stable")[:, : min(k, n)]
                np.testing.assert_array_equal(_topk_exact(a, k), expected)
                np.testing.assert_array_equal(_topk_1d_exact(a[0], k), expected[0])

    def test_archive_fast_index_matches_frozen_index_batch_and_single(self):
        rng = np.random.default_rng(7)
        docs = {
            f"ID-{i}": {
                "name": f"Incident {i}; Port {i % 5}",
                "description": (
                    f"Vessel Alpha{i} spilled diesel fuel near harbor {i % 7} channel. "
                    f"Coast Guard deployed boom {i * 3} meters."
                ),
                "location": f"Port {i % 5}, Gulf Coast {i % 3}",
                "commodity": "diesel fuel" if i % 2 == 0 else "crude oil",
                "open_date": f"2020-0{(i % 9) + 1}-15",
            }
            for i in range(40)
        }
        dv = rng.standard_normal((len(docs), 1024)).astype(np.float32)
        dv /= np.linalg.norm(dv, axis=1, keepdims=True)
        titles = [
            "Vessel Alpha3 diesel; Port 3",
            "Unknown mystery sheen; Offshore Texas",
            "Alpha12 crude oil",
            "a b",
        ]
        qv = rng.standard_normal((len(titles), 1024)).astype(np.float32)
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)

        w = policy.load()
        ref_idx = Index(docs, dv)
        ref_logits = policy.score(ref_idx.search(titles, qv), w)
        ref_top5 = topk(ref_logits, 5)
        ids = list(docs)
        pos = {k: n for n, k in enumerate(ids)}

        arch = Archive(docs, dv)
        batch_items = list(arch.prepare(titles, qv))
        for qi, (title, order, ev) in enumerate(batch_items):
            ranked = [ids[j] for j in ref_top5[qi]]
            expected_order = blind(title, docs, ranked)
            expected_ev = [float(ref_logits[qi, pos[k]]) for k in expected_order]
            self.assertEqual(order, expected_order)
            np.testing.assert_allclose(ev, expected_ev, atol=1e-5)
            # Single-query path must also match bit-for-bit order and logits
            s_title, s_order, s_ev = next(arch.prepare([title], qv[qi : qi + 1]))
            self.assertEqual(s_title, title)
            self.assertEqual(s_order, expected_order)
            np.testing.assert_allclose(s_ev, expected_ev, atol=1e-5)
            self.assertEqual(invariant(ev, w), invariant(expected_ev, w))

    def test_finalize_channel_handles_empty_last_doc_and_preserves_prev_doc_norm(self):
        rng = np.random.default_rng(123)
        # 末文档全空、倒数第二文档含多个词，且中间也有空通道文档
        docs = {
            f"ID-{i}": {
                "name": f"Incident {i}",
                "description": (
                    ""
                    if i in (2, 7)
                    else f"Vessel Bravo{i} leaked crude oil near channel {i} terminal alpha beta."
                ),
                "location": "" if i in (2, 5, 7) else f"Harbor {i}, Coastline",
                "commodity": "" if i == 7 else "crude oil",
                "open_date": "" if i == 7 else f"2021-0{(i % 9) + 1}-10",
            }
            for i in range(8)
        }
        dv = rng.standard_normal((len(docs), 1024)).astype(np.float32)
        dv /= np.linalg.norm(dv, axis=1, keepdims=True)
        titles = [
            "Vessel Bravo6 leaked crude oil; Harbor 6",
            "Bravo1 channel terminal",
        ]
        qv = rng.standard_normal((len(titles), 1024)).astype(np.float32)
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)

        w = policy.load()
        ref_idx = Index(docs, dv)
        ref_logits = policy.score(ref_idx.search(titles, qv), w)
        ref_top5 = topk(ref_logits, 5)
        ids = list(docs)
        pos = {k: n for n, k in enumerate(ids)}

        arch = Archive(docs, dv)
        for qi, (title, order, ev) in enumerate(arch.prepare(titles, qv)):
            ranked = [ids[j] for j in ref_top5[qi]]
            expected_order = blind(title, docs, ranked)
            expected_ev = [float(ref_logits[qi, pos[k]]) for k in expected_order]
            self.assertEqual(order, expected_order)
            np.testing.assert_allclose(ev, expected_ev, atol=1e-5)

    def test_lookup_rejects_empty_or_blank_titles_before_remote_embed(self):
        rng = np.random.default_rng(9)
        docs = {
            f"ID-{i}": {
                "name": f"Incident {i}",
                "description": f"Tanker {i} diesel spill offshore.",
                "location": f"Port {i}",
                "commodity": "diesel",
                "open_date": "2022-01-01",
            }
            for i in range(6)
        }
        dv = rng.standard_normal((len(docs), 1024)).astype(np.float32)
        dv /= np.linalg.norm(dv, axis=1, keepdims=True)
        arch = Archive(docs, dv)

        class _BoomEmbedClient:
            def embed_texts(self, _titles):
                raise AssertionError("空或空白标题不应发起远程 embedding 请求")

        arch._embed_client = _BoomEmbedClient()
        with self.assertRaises(ValueError):
            arch.lookup([])
        with self.assertRaises(ValueError):
            arch.lookup(["   "])


if __name__ == "__main__":
    unittest.main()
