"""Verify saved decisions, rankings and denominators offline. No model requests."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from incidents import OPTIONS, summarize
from noaa import DATA
from qwen_tools import HOLDOUT, ROOT, check_freeze, fingerprint


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def check_incidents(result):
    manifest = json.loads(DATA.read_bytes())["ids"]
    planned = [key for key, hashes in manifest.items() if hashes[1]]
    rows = result["rows"]
    require(result["source_manifest_sha256"] == fingerprint(DATA), "Changed corpus manifest")
    require(
        result["runner_sha256"] == fingerprint(DATA.with_name("incidents.py")), "Changed runner"
    )
    require(len(manifest) == result["documents"] == 898, "Corpus size")
    require([row["id"] for row in rows] == planned and len(rows) == 218, "Query ID mismatch")
    require(result["model"] == "Qwen3-8B" and result["embedding"] == "BAAI/bge-m3", "Models")
    for row in rows:
        for field in ("tfidf", "bge"):
            ids = row[field]
            require(len(set(ids)) == len(ids) == 5 and set(ids) <= manifest.keys(), row["id"])
        require(sorted(row["order"]) == sorted(row["bge"]), row["id"])
        letter = row["reply"].strip()
        chosen = row["order"][OPTIONS.index(letter)] if letter in set(OPTIONS) else None
        require(chosen == row["selected"], row["id"])
        require(row["prompt_tokens"] > 0, "Missing prompt usage")
    stats = summarize(rows)
    require(stats == result["summary"], "Incident score mismatch")
    print("NOAA", stats)


def check_tools(result):
    plan = check_freeze()
    require(result["files"] == plan["files"], "Changed files")
    require(result["freeze_sha256"] == fingerprint(HOLDOUT / "freeze.json"), "Freeze mismatch")
    require(
        result["runner_sha256"] == fingerprint(DATA.with_name("qwen_tools.py")),
        "Changed tool runner",
    )
    sys.path.insert(0, str(HOLDOUT))
    from evaluate import grade
    from evaluate import summarize as tool_summary

    cases = json.loads((HOLDOUT / "cases.json").read_bytes())
    model = "openai_compatible:Qwen3-8B"
    require(result["model"] == model, "Unexpected planner")
    for case, row in zip(cases, result["rows"], strict=True):
        args = row["raw_action"], row["mode"], row["tool"], row["arguments"]
        require(grade(case, args) == row, case["case_id"])
    stats = tool_summary(result["rows"], model)
    fallback = [r["case_id"] for r in result["rows"] if r["mode"] not in {model, "control_guard"}]
    require(
        result["fallback_case_ids"] == fallback and result["fallback_count"] == len(fallback),
        "Fallback mismatch",
    )
    require(stats == result["summary"] and stats["threshold_pct"] == 85, "Tool score mismatch")
    require(result["passed"] == (stats["meets_85"] and not fallback), "Threshold mismatch")
    print("Tools", stats["model_only"], "fallback", len(fallback))


def check_sop(result):
    stats = result["results"]
    cases = json.loads((ROOT / "data/sop_eval_50.json").read_bytes())
    require(stats["total_queries"] == len(cases) == 50 and stats["top_k"] == 5, "SOP cases")
    require(result["model"] == "BAAI/bge-m3" and result["dimensions"] == 1024, "SOP encoder")
    groups = {}
    for case, row in zip(cases, stats["query_ranks"], strict=True):
        require(
            row["query_id"] == case["query_id"] and row["target"] == case["target_doc_id"],
            "SOP label",
        )
        group = groups.setdefault(case["query_type"], Counter())
        group["total"] += 1
        for key in ("vector", "hybrid"):
            rank = row[key + "_rank"]
            require(rank is None or 1 <= rank <= 5, "Invalid rank")
            group[key + "_hits"] += int(rank is not None)
    require(groups == stats["breakdown_by_query_type"], "SOP group mismatch")
    for key in ("vector", "hybrid"):
        ranks = [r[key + "_rank"] for r in stats["query_ranks"] if r[key + "_rank"]]
        field = "vector_only" if key == "vector" else "hybrid"
        require(stats[field + "_hits"] == len(ranks), "Hit count")
        require(stats[field + "_hit_rate_pct"] == 2 * len(ranks), "Hit rate")
        require(
            stats["ranking"][key + "_rank"]
            == {"top1_hits": ranks.count(1), "mrr_at_k": round(sum(1 / r for r in ranks) / 50, 4)},
            "Rank statistics",
        )
    print("SOP", stats["vector_only_hits"], stats["hybrid_hits"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "reports/real-v1")
    output = parser.parse_args().directory
    for name, check in (
        ("incidents", check_incidents),
        ("qwen_tools", check_tools),
        ("sop", check_sop),
    ):
        check(json.loads((output / (name + ".json")).read_bytes()))
