"""Deterministic gate and split invariants (no real network calls)."""
import json
import unittest
from run import HERE, V2, select, summary


class TestGate(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "correct", "positive": True, "rank": ["correct", "a", "b", "c", "d"],
                    "qwen": "a", "v2": "a", "reply": "B", "elapsed_ms": 1}

    def test_reject_below_threshold(self):
        self.assertIsNone(select(self.row, [.1,.3,.2,.1,.1], "all_top5", .31))
        self.assertEqual(select(self.row, [.8,.3,.2,.1,.1], "all_top5", .8), "correct")

    def test_baseline_and_model_constraints(self):
        self.assertEqual(select(self.row, [.9,.1,.2,.1,.1], "baseline", 1), "a")
        self.assertIsNone(select(self.row, [.9,.1,.2,.1,.1], "base_gate", .5))
        self.assertEqual(select(self.row, [.9,.2,.99,.1,.1], "top_or_model", .5), "correct")

    def test_invalid_reply_does_not_count_as_valid_refusal(self):
        r = {**self.row, "positive": False, "reply": "invalid", "v3": None}
        self.assertIsNone(select(r, [.9,.8,.7,.6,.5], "all_top5", .5))
        self.assertEqual(summary([r], "v3")["negative_refused"], 0)
        self.assertEqual(summary([r], "v3")["invalid_model"], 1)

    def test_tie_break_is_retrieval_order(self):
        self.assertEqual(select(self.row, [.8,.8,.8,.8,.8], "all_top5", .8), "correct")

    def test_frozen_no_overlap_and_fixed_denominators(self):
        m = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        v1 = json.loads((HERE.parent / "real_v1/noaa_manifest.json").read_text(encoding="utf-8"))
        v2 = json.loads((V2 / "holdout_manifest.json").read_text(encoding="utf-8"))
        def keys(s):
            return set(s["corpus"]) | set(s["negative"])
        self.assertFalse(keys(m["dev"]) & keys(m["test"]))
        self.assertFalse(keys(m["test"]) & (set(v1["ids"]) | set(v2["fields"])))
        self.assertFalse(keys(m["dev"]) & set(v2["fields"]))
        for split in ("dev", "test"):
            s = m[split]
            self.assertEqual((len(s["corpus"]), len(s["positive"]), len(s["negative"])), (898, 100, 60))
            self.assertTrue(set(s["positive"]) <= set(s["corpus"]))
            self.assertFalse(set(s["negative"]) & set(s["corpus"]))
            self.assertEqual(len(keys(s)), 958)


if __name__ == "__main__":
    unittest.main()
