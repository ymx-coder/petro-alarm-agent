"""Compare alternative retrieval features on v1 development corpus only."""
import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
from development import rank_scores, fusion, ranks, metrics
from freeze import read
from noaa import load
from incidents import vectors
from scipy import sparse

def new_features(docs,queries):
    enriched=[" ".join([r["description"],r["location"],r["commodity"],r["open_date"]]) for r in docs.values()]
    qs=list(queries.values())
    def bm25(texts,ngram_range):
        v=CountVectorizer(ngram_range=ngram_range)
        D=v.fit_transform(texts).astype(float)
        Q=v.transform(qs).astype(float); Q.data[:]=1
        df=np.asarray((D>0).sum(axis=0)).ravel()
        idf=np.log1p((len(texts)-df+.5)/(df+.5))
        lens=np.asarray(D.sum(axis=1)).ravel()
        # Binary coverage weighted by rarity, normalized per query.
        binary=D.copy(); binary.data[:]=1
        cover=(Q.multiply(idf)@binary.T).toarray()
        cover/=np.maximum(np.asarray(Q.multiply(idf).sum(axis=1)),1e-9)
        norm=.9*(.75+.25*lens/np.mean(lens))
        A=D.tocsr()
        rr=np.repeat(np.arange(A.shape[0]),np.diff(A.indptr))
        A.data=A.data*1.9/(A.data+norm[rr])
        return (Q.multiply(idf)@A.T).toarray(),cover
    b1,c1=bm25(enriched,(1,1));b2,c2=bm25(enriched,(1,2))
    loc=[" ".join([r["location"],r["commodity"]]) or "-" for r in docs.values()]
    ll,lc=bm25(loc,(1,1))
    return {"bm25":b1,"bm25_bi":b2,"cover":c1,"cover_bi":c2,"location":lc}
def extended_rank_scores(docs,queries,dv,qv):
    s=rank_scores(docs,queries,dv,qv); s.update(new_features(docs,queries)); return s

def main(csv,old):
    bodies,q=load(csv);rows=read(csv);docs={i:rows[i] for i in bodies};ids=list(docs)
    s=rank_scores(docs,q,vectors(old/"vectors/documents.npy",bodies),vectors(old/"vectors/queries.npy",q))
    s.update(new_features(docs,q))
    configs=[{k:1} for k in s]
    for m in (1,2,4,8):
        for b in (.5,1,2,4):
            for c in (.5,1,2,4):
                for l in (0,.5,1):
                    configs.append({"meta":m,"bm25":b,"bm25_bi":b,"cover":c,"cover_bi":c,"location":l,"dense":.5,"meta_char":.5})
    r=[(w,metrics(ranks(fusion(s,w),ids),list(q))) for w in configs]
    if "--freeze" in sys.argv:
        import json
        eligible=[x for x in r if x[1][1]*100>=95*len(q)]
        w,score=max(eligible,key=lambda x:(x[1][0],x[1][1],x[1][2]))
        p=Path(__file__).with_name("rank_config.json")
        cfg=json.loads(p.read_text(encoding="utf-8"))
        cfg.update({"weights":w,"development_retrieval":{"top1":score[0],"top5":score[1],"mrr5":score[2]},"config_selection":"development only; require >=95% recall@5 then maximize top1 and MRR; BM25 and weighted query coverage"})
        p.write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
        print("Selected",cfg,flush=True)
    print("best top1",sorted(r,key=lambda x:(x[1][0],x[1][1],x[1][2]),reverse=True)[:4],flush=True)
    print("best top5",sorted(r,key=lambda x:(x[1][1],x[1][0],x[1][2]),reverse=True)[:4],flush=True)
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))

