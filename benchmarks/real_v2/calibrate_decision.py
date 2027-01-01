"""Development-only absent-source calibration of the model/ranking decision."""
from __future__ import annotations
import json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from evaluate import prompt, choose, OPTIONS
from development import fusion, ranks
from compare_extra import extended_rank_scores as rank_scores
from freeze import read
from noaa import load, digest
from incidents import vectors

def main(csv, old, positive_report, out):
    bodies,q=load(csv); rows=read(csv); docs={i:rows[i] for i in bodies};ids=list(docs)
    scores=rank_scores(docs,q,vectors(old/"vectors/documents.npy",bodies),vectors(old/"vectors/queries.npy",q))
    config=json.loads(Path(__file__).with_name("rank_config.json").read_text(encoding="utf-8"))
    s=fusion(scores,config["weights"]); pos={k:i for i,k in enumerate(q)}
    existing=json.loads(positive_report.read_text(encoding="utf-8"))["rows"]
    keys=sorted(q,key=lambda i:digest("dev-absence:"+i))[:20]
    masked=s.copy()
    for i,k in enumerate(q):masked[i,ids.index(k)]=-np.inf
    nr=ranks(masked,ids)
    def infer(k):
        i=pos[k]; top=nr[i]; order=sorted(top,key=lambda j:digest(q[k]+"\n"+docs[j]["description"]))
        p=choose(prompt(q[k],order,docs,"hybrid"));return {"id":k,"rank":top,"order":order,**p}
    with ThreadPoolExecutor(max_workers=2) as pool: negative=list(pool.map(infer,keys))
    def features(row,positive):
        k=row["id"]; i=pos[k]; top=row["rank"]; t=top[0]; reply=row["reply"].strip()
        pick=row["order"][OPTIONS.index(reply)] if len(reply)==1 and reply in OPTIONS else None
        first=ids.index(t);second=ids.index(top[1]);j=ids.index(pick) if pick is not None else None
        return {"id":k,"positive":positive,"top":t,"qwen":pick,"reply":reply,
                "meta_top":float(scores["meta"][i,first]),"meta_model":float(scores["meta"][i,j]) if j is not None else 0,
                "margin":float(s[i,first]-s[i,second]),
                "model_gap":float(s[i,first]-s[i,j]) if j is not None else 1e9}
    rows=[features(r,True) for r in existing]+[features(r,False) for r in negative]
    out.write_text(json.dumps({"features":rows,"raw_negative_calls":negative},indent=2),encoding="utf-8")
    print("calibration evidence recorded",len(existing),len(negative),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))

