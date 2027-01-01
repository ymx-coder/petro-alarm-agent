"""One-query public archive lookup using the frozen v2 policy on a development corpus.

This demonstration does not score or change the independent holdout.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from compare_extra import extended_rank_scores
from decision import decide
from development import fusion,ranks
from evaluate import prompt,choose,OPTIONS
from freeze import read
from noaa import load,digest
from incidents import vectors
from petro_alarm_agent.adapters.embeddings import OpenAICompatibleEmbeddingClient
HERE=Path(__file__).resolve().parent
def lookup(csv,dev_vectors,query):
    bodies,_=load(csv)
    rows=read(csv)
    docs={k:rows[k] for k in bodies}
    ids=list(docs)
    dv=vectors(dev_vectors/"documents.npy",bodies)
    client=OpenAICompatibleEmbeddingClient(base_url=os.environ["EMBEDDING_BASE_URL"],api_key="",model="BAAI/bge-m3",
        dimension=1024,timeout_seconds=180,strict=True,max_retries=0)
    qv=np.asarray(client.embed_texts([query]))
    if qv.shape!=(1,1024) or not np.allclose(np.linalg.norm(qv,axis=1),1,atol=1e-4):raise ValueError("unexpected query embedding")
    cfg=json.loads((HERE/"rank_config.json").read_text(encoding="utf8"))
    decision=json.loads((HERE/"decision_config.json").read_text(encoding="utf8"))
    scores=extended_rank_scores(docs,{"query":query},dv,qv)
    fused=fusion(scores,cfg["weights"])
    top=ranks(fused,ids)[0]
    order=sorted(top,key=lambda j:digest(query+"\n"+docs[j]["description"]))
    outcome=choose(prompt(query,order,docs,"hybrid"))
    reply=outcome["reply"].strip()
    pick=order[OPTIONS.index(reply)] if len(reply)==1 and reply in OPTIONS else None
    a,b=ids.index(top[0]),ids.index(top[1])
    j=ids.index(pick) if pick is not None else None
    selected,reason=decide({"top":top[0],"qwen":pick,"reply":reply,"meta_top":float(scores["meta"][0,a]),
        "meta_model":float(scores["meta"][0,j]) if j is not None else 0,
        "margin":float(fused[0,a]-fused[0,b]),"model_gap":float(fused[0,a]-fused[0,j]) if j is not None else 1e9},decision)
    return {"source":None if selected is None else "https://incidentnews.noaa.gov/incident/"+selected,
        "candidates":["https://incidentnews.noaa.gov/incident/"+k for k in top],"decision":reason,"model":outcome}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("csv",type=Path);p.add_argument("dev_vectors",type=Path);p.add_argument("query");a=p.parse_args()
    print(json.dumps(lookup(a.csv,a.dev_vectors,a.query),ensure_ascii=False,indent=2))
