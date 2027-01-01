import unittest
import numpy as np
from development import fusion, ranks, metrics
from evaluate import candidate, prompt
from decision import decide

class TestV2(unittest.TestCase):
    def test_fusion_constant(self):
        a={"dense":np.ones((1,3)), "meta":np.array([[.3,.2,.1]])}
        self.assertEqual(ranks(fusion(a,{"dense":1,"meta":1}),["b","a","c"]),[["b","a","c"]])
    def test_score_misses(self):
        self.assertEqual(metrics([["a","b"],["c","b"],["a"]],["a","b","d"]),(1,2,.5))
    def test_no_title_id_leakage(self):
        doc={"description":"A fictional record", "location":"Somewhere", "commodity":"Oil","open_date":"2020-01-01","name":"DO_NOT_INDEX_TITLE", "id":"DO_NOT_INDEX_ID"}
        v=candidate(doc)
        self.assertNotIn(doc["name"],v)
        self.assertNotIn(doc["id"],v)
        msgs=prompt("question",["one","two","three","four","five"],{i:doc for i in ["one","two","three","four","five"]},"hybrid")
        self.assertNotIn("DO_NOT_INDEX",str(msgs))
        self.assertNotIn("one",str(msgs[1]["content"]))
    def test_weak_evidence_abstains(self):
        f={"reply":"Z","qwen":None,"top":"a","meta_top":.01,"meta_model":0,"margin":100,"model_gap":1e9}
        c={"minimum_lexical":.1,"strong_margin":1,"switch_gap":1}
        self.assertEqual(decide(f,c),(None,"insufficient_evidence"))
    def test_rank_overrides_unsupported_switch(self):
        f={"reply":"B","qwen":"b","top":"a","meta_top":.5,"meta_model":.2,"margin":5,"model_gap":5}
        c={"minimum_lexical":.1,"strong_margin":1,"switch_gap":1}
        self.assertEqual(decide(f,c),("a","rank_supported"))
    def test_invalid_reply_not_abstention(self):
        f={"reply":"AA","qwen":None,"top":"a","meta_top":.5,"meta_model":0,"margin":5,"model_gap":1e9}
        c={"minimum_lexical":.1,"strong_margin":1,"switch_gap":1}
        self.assertEqual(decide(f,c),(None,"invalid_model"))
if __name__=="__main__":
    unittest.main()

