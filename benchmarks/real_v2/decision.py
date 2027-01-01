"""Confidence-gated reranking policy; selects parameters on development only."""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np
CONFIG=Path(__file__).with_name("decision_config.json")

def decide(features,cfg):
    q=features["qwen"]
    top=features["top"]
    if features["reply"] not in ("A","B","C","D","E","Z"):
        return None,"invalid_model"
    if (q is not None and features["meta_model"]>=cfg["minimum_lexical"]
            and features["model_gap"]<=cfg["switch_gap"]):
        return q,"model_supported"
    if (features["meta_top"]>=cfg["minimum_lexical"]
            and features["margin"]>=cfg["strong_margin"]):
        return top,"rank_supported"
    return None,"insufficient_evidence"

def calibrate(data):
    rows=json.loads(data.read_text(encoding="utf-8"))["features"]
    positives=[r for r in rows if r["positive"]]; negatives=[r for r in rows if not r["positive"]]
    threshold_grid=[0,.05,.1,.15,.2,.25,.3,.35,.4,.5]
    margin_grid=[0,1,2,5,10,20,40,80]
    gap_grid=[0,1,2,5,10,20,40,80]
    results=[]
    for t,m,g in itertools.product(threshold_grid,margin_grid,gap_grid):
        cfg={"minimum_lexical":t,"strong_margin":m,"switch_gap":g}
        correct=sum(decide(r,cfg)[0]==r["id"] for r in positives)
        refused=sum(decide(r,cfg)[0] is None for r in negatives)
        abstained=sum(decide(r,cfg)[0] is None for r in positives)
        results.append((cfg,correct,refused,abstained))
    feasible=[r for r in results if r[2]*2>=len(negatives)]
    best=max(feasible or results,key=lambda x:(x[1],x[2],-x[3],x[0]["minimum_lexical"],-x[0]["switch_gap"]))
    cfg,correct,refused,abstained=best
    cfg.update({"development_positive":len(positives),"development_correct":correct,
                "development_negative":len(negatives),"development_negative_refused":refused,
                "development_positive_abstained":abstained,
                "selection":"maximize development positive correctness subject to at least 50% simulated-absence rejection; tie-break on rejection and positive abstention"})
    with CONFIG.open("x",encoding="utf-8") as f:json.dump(cfg,f,indent=2);f.write("\n")
    print(cfg)
if __name__=="__main__":calibrate(Path(sys.argv[1]))

