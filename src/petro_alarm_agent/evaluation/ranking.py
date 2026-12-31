"""保留规程排名与三次路由错误明细，便于复查每次迭代的收益和退化。"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from petro_alarm_agent.agent import load_prompt_bundle
from petro_alarm_agent.agent.tool_calls import validate_decision
from petro_alarm_agent.config import Settings
from petro_alarm_agent.security import extract_device_ids, extract_fault_codes


def eval_sop_retrieval_50(
    *,
    repo: Any,
    queries_data: list[dict[str, str]],
    top_k: int = 5,
) -> dict[str, Any]:
    """每条问询只记一次命中，单独统计前 k 条内首个相关规程的倒数排名。"""
    if not queries_data:
        raise ValueError("检索评测至少需要一个样例。")
    if top_k < 1:
        raise ValueError("top_k 必须大于零。")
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
    """评测 80 条工具选择回归用例：同时记录原始 raw_action 与 validate_decision 校验后的实际 executable_tool。"""
    results_by_version: dict[str, dict[str, Any]] = {}
    previous: set[str] | None = None
    all_modes: Counter[str] = Counter()
    is_remote = str(getattr(llm_client, "mode", "")).startswith("openai_compatible")

    for version in ("v0_baseline", "v1_refined", "v2_final"):
        bundle = load_prompt_bundle(settings.prompts_dir, version)

        def _eval_one(case: dict[str, Any], b: dict[str, Any] = bundle) -> dict[str, Any]:
            user_msg = str(case["user_message"])
            explicit_devices = extract_device_ids(user_msg)
            explicit_codes = extract_fault_codes(user_msg)
            eff_device = (
                explicit_devices[0] if len(explicit_devices) == 1 else case["active_device_id"]
            )
            switched_device = bool(
                case["active_device_id"] and eff_device
                and eff_device != case["active_device_id"]
            )
            eff_code = (
                explicit_codes[0] if len(explicit_codes) == 1
                else (None if switched_device else case["active_fault_code"])
            )

            decision = llm_client.decide_tool(
                prompt_bundle=b,
                user_message=user_msg,
                active_device_id=eff_device,
                active_fault_code=eff_code,
                rolling_summary="",
                recent_messages=[],
            )
            executable_tool, _ = validate_decision(decision, eff_device, eff_code)
            return {
                "case_id": case["case_id"],
                "user_message": user_msg,
                "expected": case["expected_tool"],
                "raw_action": decision.action,
                "executable_tool": executable_tool,
                "actual": executable_tool,
                "validation_demoted": decision.action != executable_tool,
                "model_mode": decision.model_mode,
            }

        if is_remote:
            with ThreadPoolExecutor(max_workers=8) as ex:
                decisions = list(ex.map(_eval_one, cases_data))
        else:
            decisions = [_eval_one(case) for case in cases_data]

        # 降级后选对工具也要计入降级。按返回的决策逐条归类，避免并发调用污染统计。
        modes = Counter(row["model_mode"] for row in decisions)
        all_modes.update(modes)
        errors = [row for row in decisions if row["executable_tool"] != row["expected"]]
        raw_errors = [row for row in decisions if row["raw_action"] != row["expected"]]
        model_rows = [
            row for row in decisions
            if (
                row["model_mode"].startswith("openai_compatible") if is_remote
                else row["model_mode"] == llm_client.mode
            )
        ]
        model_errors = [row for row in model_rows if row["executable_tool"] != row["expected"]]
        demoted_count = sum(1 for row in decisions if row["validation_demoted"])

        total = len(cases_data)
        err_cnt = len(errors)
        raw_err_cnt = len(raw_errors)
        model_total = len(model_rows)
        model_correct = model_total - len(model_errors)
        current = {row["case_id"] for row in errors}
        results_by_version[version] = {
            "total_cases": total,
            "mode_counts": dict(modes),
            "fallback_count": modes["offline_schema_router_fallback"],
            "case_modes": {row["case_id"]: row["model_mode"] for row in decisions},
            "error_count": err_cnt,
            "correct_count": total - err_cnt,
            "accuracy_pct": round((total - err_cnt) / max(total, 1) * 100.0, 2),
            "raw_error_count": raw_err_cnt,
            "raw_accuracy_pct": round((total - raw_err_cnt) / max(total, 1) * 100.0, 2),
            "validation_demoted_count": demoted_count,
            "model_only_total": model_total,
            "model_only_mode": llm_client.mode,
            "model_only_correct": model_correct,
            "model_only_error_count": len(model_errors),
            "model_only_accuracy_pct": (
                round(model_correct / model_total * 100.0, 2) if model_total else 0.0
            ),
            "errors": errors,
            "corrected_since_previous": sorted(previous - current) if previous is not None else [],
            "new_errors": sorted(current - previous) if previous is not None else [],
        }
        previous = current

    return {
        "total_cases": len(cases_data),
        "configured_router_mode": llm_client.mode,
        "router_mode": next(iter(all_modes)) if len(all_modes) == 1 else "mixed",
        "total_decisions": all_modes.total(),
        "mode_counts": dict(all_modes),
        "fallback_count": all_modes["offline_schema_router_fallback"],
        "note": (
            "三版均回放相同用例，按 validate_decision 校验后的可执行工具 executable_tool 计分，"
            "同时保留 raw_action 与当前配置路由器独立决策准确率（排除前置规则及远程降级）。"
        ),
        "iterations": results_by_version,
    }
