"""Development-only ranking diagnostics. Held-out records are not loaded."""
import json, math, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"real_v1"))
from noaa import load, digest
from incidents import vectors
from freeze import read

def rank_scores(docs, queries, dv, qv):
    ids=list(docs)
    bodies=[d["description"] for d in docs.values()]
    enriched=[" ".join([d["description"],d["location"],d["commodity"],d["open_date"]]) for d in docs.values()]
    qs=list(queries.values())
    def sim(texts, **params):
        v=TfidfVectorizer(sublinear_tf=True,**params)
        mat=v.fit_transform(texts)
        return (v.transform(qs)@mat.T).toarray()
    return {
        "word":sim(bodies,ngram_range=(1,2)),
        "char":sim(bodies,analyzer="char_wb",ngram_range=(3,5),min_df=2),
        "meta":sim(enriched,ngram_range=(1,2)),
        "meta_char":sim(enriched,analyzer="char_wb",ngram_range=(3,5),min_df=2),
        "dense":qv@dv.T,
    }

def fusion(scores, weights):
    # Normalize within each query, so lexical and dense ranges are comparable.
    total=np.zeros_like(scores["dense"],dtype=np.float64)
    for name,w in weights.items():
        a=scores[name].astype(np.float64)
        # Scale using the score spread; zero differences carry no evidence.
        std=a.std(axis=1,keepdims=True)
        total+=w*(a-a.mean(axis=1,keepdims=True))/np.maximum(std,1e-6)
    return total

def ranks(s, ids, k=5):
    return [[ids[i] for i in row] for row in np.argsort(-s,axis=1,kind="stable")[:,:k]]

def metrics(pred,expected):
    rr=[1/(p.index(t)+1) if t in p else 0 for p,t in zip(pred,expected,strict=True)]
    return (rr.count(1),len(rr)-rr.count(0),round(sum(rr)/len(rr),4))

def main(csv, old_out, out):
    bodies, queries=load(csv)
    rows=read(csv)
    docs={i:rows[i] for i in bodies}
    scores=rank_scores(docs,queries,vectors(old_out/"vectors/documents.npy",bodies),vectors(old_out/"vectors/queries.npy",queries))
    ids=list(docs)
    configs=[{name:1} for name in scores]
    for dense in (.1,.25,.5,1,2):
        for meta in (.25,.5,1,2):
            configs.append({"word":1,"char":1,"meta":meta,"meta_char":meta,"dense":dense})
    result=[]
    for w in configs:
        r=ranks(fusion(scores,w),ids)
        result.append({"weights":w,"scores":metrics(r,list(queries))})
    result.sort(key=lambda x:(x["scores"][1],x["scores"][0],x["scores"][2]),reverse=True)
    prior=json.loads((ROOT.parent/"reports/real-v1/incidents.json").read_text(encoding="utf-8"))
    errors=[]
    for row in prior["rows"]:
        k=row["id"]
        if row["selected"]==k:continue
        errors.append({"id":k,"category":"missing_from_dense_top5" if k not in row["bge"] else "reranker_changed_correct_top1" if row["bge"][0]==k else "reranker_failed_lower_candidate",
                       "tfidf_position":row["tfidf"].index(k)+1 if k in row["tfidf"] else None,
                       "dense_position":row["bge"].index(k)+1 if k in row["bge"] else None,
                       "original_selected":row["selected"],"original_reply":row["reply"],
                       "title":queries[k],"body_chars":len(bodies[k]),
                       "location_present":bool(docs[k]["location"])})
    out.write_text(json.dumps({"ranking_grid":result,"each_original_error":errors},indent=2,ensure_ascii=False),encoding="utf-8")
    print("errors",len(errors),"best",result[:8])
if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))

