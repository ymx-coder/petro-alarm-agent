"""Independently recompute headline metrics and verify the frozen evaluation contract."""
import json, hashlib, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(path):
    manifest=json.loads((HERE/"holdout_manifest.json").read_text(encoding="utf-8"))
    freeze=json.loads((HERE/"frozen_run.json").read_text(encoding="utf-8"))
    for file,want in freeze.items():
        if sha(HERE/file)!=want: raise ValueError("Frozen code/data mismatch: "+file)
    r=json.loads(path.read_text(encoding="utf-8"))
    assert r["split"]=="holdout" and r["model"]=="Qwen3-8B" and r["embedding"]=="BAAI/bge-m3"
    assert r["config_sha256"]==sha(HERE/"rank_config.json")
    assert r["decision_sha256"]==sha(HERE/"decision_config.json")
    expected=set(manifest["positive"]+manifest["negative"])
    for mode in ["baseline","hybrid"]:
        rows=[x for x in r["rows"] if x["mode"]==mode]
        assert len(rows)==120 and {x["id"] for x in rows}==expected
        for x in rows:
            assert x["positive"]==(x["id"] in manifest["positive"])
            assert len(x["rank"])==5 and len(set(x["rank"]))==5 and set(x["rank"])<=set(manifest["corpus"])
            assert set(x["rank"])==set(x["order"])
            assert x["selected"] is None or x["selected"] in x["rank"]
        p=[x for x in rows if x["positive"]]; n=[x for x in rows if not x["positive"]]
        correct=sum(x["selected"]==x["id"] for x in p)
        refusal=sum(x["selected"] is None and (x["reply"].strip()=="Z" or x["gate_rejected"]) for x in n)
        assert r["summary"][mode]["correct"]==correct
        assert r["summary"][mode]["accuracy_pct"]==correct
        assert r["summary"][mode]["negative_abstained"]==refusal
        assert r["summary"][mode]["meets_85"]==(correct>=85)
        print(mode,correct,"/100; correct negative abstention",refusal,"/20")
if __name__=="__main__":verify(Path(sys.argv[1]))

