"""Offline regression tests for the public-incident evaluator."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from incidents import prompt, summarize, vectors
from noaa import DATA, digest


class IncidentTests(unittest.TestCase):
    def test_no_id_or_expected_label_in_prompt(self):
        messages = prompt("example search", [f"body {i}" for i in range(5)])
        request = json.loads(messages[1]["content"])
        self.assertEqual(set(request), {"title", "reports"})
        self.assertEqual(
            request["reports"], dict(zip("ABCDE", [f"body {i}" for i in range(5)], strict=True))
        )

    def test_all_failures_stay_in_denominator(self):
        rows = [
            {
                "id": target,
                "selected": chosen,
                "reply": text,
                "bge": list("12345"),
                "tfidf": list("54321"),
            }
            for target, chosen, text in (
                ("2", "2", "B"),
                ("1", None, "Z"),
                ("8", "3", "C"),
                ("9", None, "AB"),
            )
        ]
        scores = summarize(rows)
        self.assertEqual(scores["count"], 4)
        self.assertEqual(scores["bge"], {"top1": 1, "top5": 2, "mrr5": 0.375})
        self.assertEqual(
            scores["qwen"],
            {
                "correct": 1,
                "wrong": 1,
                "abstained": 1,
                "invalid": 1,
                "accuracy_pct": 25.0,
                "meets_85": False,
            },
        )

    def test_threshold_has_no_rounding_shortcut(self):
        ok = {
            "id": "1",
            "selected": "1",
            "reply": "A",
            "bge": list("12345"),
            "tfidf": list("12345"),
        }
        bad = {**ok, "selected": None, "reply": "Z"}
        for correct in (185, 186):
            rows = [ok] * correct + [bad] * (218 - correct)
            self.assertEqual(summarize(rows)["qwen"]["meets_85"], correct == 186)

    def test_wrong_document_order_aborts(self):
        inputs = {"one": "alpha", "two": "beta"}
        key = digest(json.dumps(list(inputs.values())))
        batch = np.eye(2, 1024, dtype=np.float32)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.npy"
            np.save(path.with_name(f"documents_{key}.npy"), batch)
            np.save(path, batch[::-1])
            with self.assertRaisesRegex(ValueError, "alignment"):
                vectors(path, inputs)

    def test_source_snapshot(self):
        ids = json.loads(DATA.read_bytes())["ids"]
        self.assertEqual(len(ids), 898)
        self.assertEqual(len({name for _, name in ids.values() if name}), 218)
        self.assertEqual(len({body for body, _ in ids.values()}), 898)


if __name__ == "__main__":
    unittest.main()
