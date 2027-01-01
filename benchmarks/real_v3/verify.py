"""Recompute published counts from frozen raw rows without model calls."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from run import CONFIG, HERE, V2, FEATURES, decide, fingerprint, read, scores_for, select, summary


def verify(path):
    result = read(path)
    manifest = read(HERE / "manifest.json")
    split = result["split"]
    s = manifest[split]
    assert result["manifest_sha256"] == fingerprint(HERE / "manifest.json")
    assert result["runner_sha256"] == fingerprint(HERE / "run.py")
    assert result["rank_config_sha256"] == fingerprint(V2 / "rank_config.json")
    assert result["v2_decision_sha256"] == fingerprint(V2 / "decision_config.json")
    assert result["model_meta"]["n_params"] == 8190735360
    assert result["model_meta"]["ftype"] == "Q4_K - Medium"
    assert result["features"] == list(FEATURES)
    old = read(V2 / "decision_config.json")
    cfg = read(CONFIG) if split == "test" else None
    if cfg:
        assert result["v3_calibration_sha256"] == fingerprint(CONFIG)
        assert cfg["manifest_sha256"] == result["manifest_sha256"]
        assert cfg["runner_sha256"] == result["runner_sha256"]
    rows = result["rows"]
    assert [r["id"] for r in rows] == s["positive"] + s["negative"]
    for r in rows:
        assert r["positive"] == (r["id"] in s["positive"])
        assert len(set(r["rank"])) == 5 and set(r["rank"]) == set(r["order"])
        assert set(r["rank"]) <= set(s["corpus"])
        assert [c["id"] for c in r["candidates"]] == r["rank"]
        reply = r["reply"].strip()
        model_pick = r["order"]["ABCDE".index(reply)] if len(reply) == 1 and reply in "ABCDE" else None
        assert model_pick == r["qwen"]
        fs = {c["id"]: dict(zip(FEATURES, c["features"], strict=True)) for c in r["candidates"]}
        top = r["rank"][0]
        f = {"top": top, "qwen": model_pick, "reply": reply,
             "meta_top": fs[top]["meta"], "margin": fs[top]["fused_margin"],
             "meta_model": fs[model_pick]["meta"] if model_pick else 0,
             "model_gap": (0 if model_pick == top else -fs[model_pick]["fused_margin"]) if model_pick else 1e9}
        original, reason = decide(f, old)
        assert original == r["v2"] and reason == r["v2_reason"]
        if cfg:
            scores = scores_for(r, cfg)
            assert np.allclose(scores, r["scores_v3"], atol=1e-10)
            assert select(r, scores, cfg["strategy"], cfg["threshold"]) == r["v3"]
    for key in result["summary"]:
        assert summary(rows, key) == result["summary"][key]
    print(result["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    verify(parser.parse_args().report)
