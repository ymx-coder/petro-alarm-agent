"""Encode disjoint held-out records; does not evaluate or expose their outcomes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"real_v1"))
from noaa import encode
from freeze import load
if __name__=="__main__":
    docs,queries,_=load(Path(sys.argv[1]))
    encode({i:r["description"] for i,r in docs.items()}, queries,Path(sys.argv[2]))

