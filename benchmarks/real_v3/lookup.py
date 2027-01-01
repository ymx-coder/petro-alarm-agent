"""Perform an independent public-archive lookup with the frozen v3 gate."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
from run import (CONFIG, HERE, V2, OPTIONS, candidate_features, choose, decide,
                 extended_rank_scores, fingerprint, fusion, load, prompt, ranks,
                 read, read_documents, scores_for, select, sha)
from petro_alarm_agent.adapters.embeddings import OpenAICompatibleEmbeddingClient


def lookup(csv, old, directory, query):
    if not query.strip():
        raise ValueError("Expected nonempty query")
    cfg = read(CONFIG)
    if cfg["manifest_sha256"] != fingerprint(HERE / "manifest.json"):
        raise ValueError("Calibration manifest changed")
    # The demonstration uses development corpus documents only. No held-out labels.
    docs, _, _ = load(csv, "dev")
    dv = read_documents(csv, docs, directory, old, "dev")
    client = OpenAICompatibleEmbeddingClient(base_url=os.environ["EMBEDDING_BASE_URL"], api_key="",
        model="BAAI/bge-m3", dimension=1024, timeout_seconds=180, strict=True, max_retries=0)
    qv = np.asarray(client.embed_texts([query]))
    if qv.shape != (1,1024) or not np.allclose(np.linalg.norm(qv, axis=1),1,atol=1e-4):
        raise ValueError("Unexpected query embedding")
    ids = list(docs)
    scores = extended_rank_scores(docs, {"query": query}, dv, qv)
    fused = fusion(scores, read(V2 / "rank_config.json")["weights"])
    top = ranks(fused, ids)[0]
    order = sorted(top, key=lambda k: sha(query + "\n" + docs[k]["description"]))
    outcome = choose(prompt(query, order, docs, "hybrid"))
    reply = outcome["reply"].strip()
    pick = order[OPTIONS.index(reply)] if len(reply)==1 and reply in OPTIONS else None
    a,b=ids.index(top[0]),ids.index(top[1])
    j=ids.index(pick) if pick is not None else None
    old,_=decide({"top":top[0],"qwen":pick,"reply":reply,
        "meta_top":float(scores["meta"][0,a]),"meta_model":float(scores["meta"][0,j]) if j is not None else 0,
        "margin":float(fused[0,a]-fused[0,b]),"model_gap":float(fused[0,a]-fused[0,j]) if j is not None else 1e9},
        read(V2 / "decision_config.json"))
    row={"v2":old,"qwen":pick,"rank":top,"reply":reply,"candidates":[
        {"id":k,"features":candidate_features(scores,fused,0,ids.index(k),i,k==pick,reply)}
        for i,k in enumerate(top,1)]}
    confidence=scores_for(row,cfg)
    selected=select(row,confidence,cfg["strategy"],cfg["threshold"])
    url=lambda k: "https://incidentnews.noaa.gov/incident/"+k if k is not None else None
    return {"source":url(selected),"previous_source":url(old),"candidate_sources":[url(k) for k in top],
        "decision":"selected" if selected is not None else "insufficient_evidence",
        "threshold":cfg["threshold"],"candidate_gate_scores":confidence,"model":outcome}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path);p.add_argument("old",type=Path);p.add_argument("directory",type=Path);p.add_argument("query")
    a=p.parse_args();print(json.dumps(lookup(a.csv,a.old,a.directory,a.query),indent=2,ensure_ascii=False))
