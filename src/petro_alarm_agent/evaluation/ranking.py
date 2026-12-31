"""保留规程排名与三次路由错误明细，便于复查每次迭代的收益和退化。"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from petro_alarm_agent.agent import load_prompt_bundle
from petro_alarm_agent.config import Settings


def eval_sop_retrieval_50(
    *,
    repo: Any,
    queries_data: list[dict[str, str]],
    top_k: int = 5,
) -> dict[str, Any]:
    """每条问询只记一次命中，单独统计前 k 条内首个相关规程的倒数排名。"""
    ranks = []
    vec_hits = 0
    hybrid_hits = 0
    by_type: dict[str, dict[str, int]] = {}
    hybrid_misses: list[dict[str, Any]] = []

    for item in queries_data:
        q = item["query"]
        target = item["target_doc_id"]
        qtype = item["query_type"]
        bucket = by_type.setdefault(qtype, {"total": 0, "vector_hits": 0, "hybrid_hits": 0})
        bucket["total"] += 1

        vec_ids = [h.doc_id for h in repo.search_sops(q, top_k=top_k, mode="vector_only")]
        hyb_ids = [h.doc_id for h in repo.search_sops(q, top_k=top_k, mode="hybrid")]
        ranks.append(
            {
                "query_id": item["query_id"],
                "target": target,
                "vector_rank": vec_ids.index(target) + 1 if target in vec_ids else None,
                "hybrid_rank": hyb_ids.index(target) + 1 if target in hyb_ids else None,
            }
        )
        if target in vec_ids:
            vec_hits += 1
            bucket["vector_hits"] += 1
        if target in hyb_ids:
            hybrid_hits += 1
            bucket["hybrid_hits"] += 1
        else:
            hybrid_misses.append(
                {
                    "query_id": item["query_id"],
                    "query": q,
                    "target_doc_id": target,
                    "returned_doc_ids": hyb_ids,
                }
            )

    total = len(queries_data)
    vec_rate = round(vec_hits / total * 100.0, 2)
    hyb_rate = round(hybrid_hits / total * 100.0, 2)
    return {
        "total_queries": total,
        "query_ranks": ranks,
        "ranking": {
            mode: {
                "top1_hits": sum(row[mode] == 1 for row in ranks),
                "mrr_at_k": round(sum(1 / row[mode] for row in ranks if row[mode]) / total, 4),
            }
            for mode in ("vector_rank", "hybrid_rank")
        },
        "top_k": top_k,
        "vector_only_hits": vec_hits,
        "vector_only_hit_rate_pct": vec_rate,
        "hybrid_hits": hybrid_hits,
        "hybrid_hit_rate_pct": hyb_rate,
        "absolute_gain_pct": round(hyb_rate - vec_rate, 2),
        "breakdown_by_query_type": by_type,
        "hybrid_misses": hybrid_misses,
    }


def eval_tool_selection_80(
    *,
    settings: Settings,
    llm_client: Any,
    cases_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """评测 80 条工具选择回归用例在 v0/v1/v2 三版提示词与工具 Schema 描述上的表现。"""
    results_by_version: dict[str, dict[str, Any]] = {}
    previous: set[str] | None = None
    is_remote = str(getattr(llm_client, "mode", "")).startswith("openai_compatible")

    for version in ("v0_baseline", "v1_refined", "v2_final"):
        bundle = load_prompt_bundle(settings.prompts_dir, version)

        def _eval_one(case: dict[str, Any], b: dict[str, Any] = bundle) -> dict[str, Any] | None:
            decision = llm_client.decide_tool(
                prompt_bundle=b,
                user_message=str(case["user_message"]),
                active_device_id=case["active_device_id"],
                active_fault_code=case["active_fault_code"],
                rolling_summary="",
                recent_messages=[],
            )
            if decision.action != case["expected_tool"]:
                return {
                    "case_id": case["case_id"],
                    "user_message": case["user_message"],
                    "expected": case["expected_tool"],
                    "actual": decision.action,
                }
            return None

        if is_remote:
            with ThreadPoolExecutor(max_workers=8) as ex:
                raw_errors = list(ex.map(_eval_one, cases_data))
        else:
            raw_errors = [_eval_one(case) for case in cases_data]
        errors = [e for e in raw_errors if e is not None]
        total = len(cases_data)
        err_cnt = len(errors)
        current = {row["case_id"] for row in errors}
        results_by_version[version] = {
            "total_cases": total,
            "error_count": err_cnt,
            "correct_count": total - err_cnt,
            "accuracy_pct": round((total - err_cnt) / total * 100.0, 2),
            "errors": errors,
            "corrected_since_previous": sorted(previous - current) if previous is not None else [],
            "new_errors": sorted(current - previous) if previous is not None else [],
        }
        previous = current

    return {
        "total_cases": len(cases_data),
        "router_mode": llm_client.mode,
        "note": "三版提示词与工具描述共用 80 条回归集；错误数反映回归集上的迭代变化。",
        "iterations": results_by_version,
    }
