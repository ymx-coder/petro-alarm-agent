"""Record per-error development diagnostics after the final lexical/dense fusion."""
import json, sys
from pathlib import Path
from compare_extra import extended_rank_scores
from development import fusion,ranks
from freeze import read
from noaa import load
from incidents import vectors
def main(csv,old,source,out):
    d,q=load(csv);rows=read(csv);docs={i:rows[i] for i in d};ids=list(d)
    cfg=json.loads(Path(__file__).with_name("rank_config.json").read_text(encoding="utf-8"))
    scores=extended_rank_scores(docs,q,vectors(old/"vectors/documents.npy",d),vectors(old/"vectors/queries.npy",q))
    f=fusion(scores,cfg["weights"]);p=ranks(f,ids)
    z=json.loads(source.read_text(encoding="utf-8"));index={k:i for i,k in enumerate(q)}
    for e in z["each_original_error"]:
        k=e["id"]; i=index[k]; top=p[i];j=ids.index(k)
        e.update({"hybrid_rank":top.index(k)+1 if k in top else None,"hybrid_top5":top,
                  "target_metadata_location":docs[k]["location"],"target_metadata_commodity":docs[k]["commodity"],
                  "target_metadata_lexical_score":round(float(scores["meta"][i,j]),5),
                  "hybrid_recall_recovered":k in top and e["dense_position"] is None})
    z["final_dev_rank_config"]=cfg
    out.write_text(json.dumps(z,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("development original errors",len(z["each_original_error"]),"recovered missing in top5",sum(e["hybrid_recall_recovered"] for e in z["each_original_error"]))
if __name__=="__main__":main(*map(Path,sys.argv[1:]))

