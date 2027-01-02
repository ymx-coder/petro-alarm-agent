import unittest

import numpy as np
from evidence import Channel, tokens, topk
from policy import decide


class Contract(unittest.TestCase):
    def test_ties_and_sizes(self):
        rng = np.random.default_rng(85)
        for n in [1, 5, 898]:
            a = rng.integers(0, 6, (50, n)).astype("f")
            for k in [1, 5, 8, 32]:
                np.testing.assert_array_equal(
                    topk(a, k), np.argsort(-a, axis=1, kind="stable")[:, :k]
                )

    def test_unseen_identity_reduces_coverage(self):
        v = Channel(["port west", "port east"], tokens)
        scores = v.score(["port", "port newname"])[1]
        self.assertLess(scores[1, 0], scores[0, 0])

    def test_bad_output_cannot_score_as_rejection(self):
        self.assertEqual(decide([200] * 5, "", {}), (None, "invalid"))

    def test_no_evidence(self):
        cfg = dict(threshold=0, abstention_cost=0, model_vote=1)
        self.assertIsNone(decide([-10, -600, -601, -605, -609], "A", cfg)[0])
        self.assertIsNone(decide([-10, -600, -601, -605, -609], "Z", cfg)[0])

    def test_model_can_break_close_ties(self):
        cfg = dict(threshold=0, abstention_cost=0, model_vote=1)
        self.assertEqual(decide([1, 1.5, -1, -2, -3], "A", cfg)[0], 0)


if __name__ == "__main__":
    unittest.main()
