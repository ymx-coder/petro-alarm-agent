"""保留规程排名与三次路由错误明细，便于复查每次迭代的收益和退化。"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from petro_alarm_agent.adapters.llm import ToolDecision
from petro_alarm_agent.agent import load_prompt_bundle
from petro_alarm_agent.agent.tool_calls import validate_decision
from petro_alarm_agent.config import Settings
from petro_alarm_agent.security import (
    detect_control_intent,
    extract_device_ids,
    extract_fault_codes,
)

# 非模型决策来源（61）：控制守卫与离线路由器都不能冒充模型准确率。
_NON_MODEL_MODES = frozenset(
    {"control_guard", "offline_schema_router", "offline_schema_router_fallback"}
)


def _production_slots(case: dict[str, Any]) -> tuple[str | None, str | None]:
    """按生产图 ingest_and_guard 的口径合并槽位（59）。

    消息中显式设备/故障码覆盖会话槽位；切换到另一台设备时旧故障码作废；
    一次出现多台设备或多个故障码在生产会被直接拒绝，评测清单出现即报错，
    不再静默退回旧槽位把口径做假。
    """
    devices = extract_device_ids(str(case["user_message"]))
    codes = extract_fault_codes(str(case["user_message"]))
    if len(devices) > 1 or len(codes) > 1:
        raise ValueError(
            f"工具回归用例 {case.get('case_id')} 同时含多台设备或多个故障码，"
            "生产口径会直接拒绝，不能计入工具选择评测。"
        )
    prev_device = case.get("active_device_id")
    prev_code = case.get("active_fault_code")
    active_device = devices[0] if devices else prev_device
    switched = bool(prev_device and active_device and active_device != prev_device)
    active_code = codes[0] if codes else (None if switched else prev_code)
    return active_device, active_code


def _expected_arguments(
    case: dict[str, Any], device_id: str | None, fault_code: str | None
) -> dict[str, Any]:
    """期望参数（60）：清单显式给出则用清单，否则按生产槽位与消息推导。"""
    explicit = case.get("expected_arguments")
    if isinstance(explicit, dict):
        return dict(explicit)
    tool = str(case["expected_tool"])
    if tool == "get_device_status":
        return {"device_id": device_id}
    if tool == "get_recent_alarms":
        import re

        match = re.search(r"(?<!\d)(\d+)(?!\d)\s*小时", str(case["user_message"]))
        return {"device_id": device_id, "hours": int(match.group(1)) if match else 24}
    if tool == "search_sop":
        return {"fault_code": fault_code}
    return {}


def _arguments_correct(
    tool: str, arguments: dict[str, Any], expected: dict[str, Any]
) -> bool:
    """参数逐项核对（60）：选对工具名但参数错位同样计错。"""
    if tool in ("resolve_device", "search_sop"):
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return False
    for key, want in expected.items():
        got = arguments.get(key)
        if isinstance(want, str) and isinstance(got, str):
            if got.strip().upper() != want.strip().upper():
                return False
        elif isinstance(got, bool) != isinstance(want, bool) or got != want:
            return False
    return True



def _require_unique_ids(rows: list[dict[str, Any]], field: str) -> None:
    seen: set[str] = set()
    for row in rows:
        key = row.get(field)
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f"Missing, invalid or duplicate {field}: {key!r}")
        seen.add(key)


def _ranked_doc_ids(hits: Any, top_k: int, mode: str) -> list[str]:
    ids = [hit.doc_id for hit in hits]
    if len(ids) > top_k:
        raise ValueError(f"{mode} returned more than top_k={top_k} results")
    if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in ids):
        raise ValueError(f"{mode} returned an invalid document ID")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{mode} returned duplicate document IDs")
    return ids


def eval_sop_retrieval_50(
    *,
    repo: Any,
    queries_data: list[dict[str, str]],
    top_k: int = 5,
) -> dict[str, Any]:
    """每条问询只记一次命中，单独统计前 k 条内首个相关规程的倒数排名。"""
    if not queries_data:
        raise ValueError("规程检索评测至少需要一条问询样例。")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
        raise ValueError("top_k must be an integer from 1 to 20")
    _require_unique_ids(queries_data, "query_id")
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

        # 与生产 collect_sop_evidence 同口径传槽位（71）：显式设备号定 device_type
        # 过滤、显式故障码作 fault_code；两种模式传同一槽位，只差混合加分本身。
        devices = extract_device_ids(q)
        codes = extract_fault_codes(q)
        device_type = None
        if len(devices) == 1 and hasattr(repo, "get_device"):
            record = repo.get_device(devices[0])
            device_type = record.device_type if record is not None else None
        fault_code = codes[0] if len(codes) == 1 else None
        vec_ids = _ranked_doc_ids(
            repo.search_sops(
                q, fault_code=fault_code, device_type=device_type,
                top_k=top_k, mode="vector_only",
            ),
            top_k, "vector_only",
        )
        hyb_ids = _ranked_doc_ids(
            repo.search_sops(
                q, fault_code=fault_code, device_type=device_type,
                top_k=top_k, mode="hybrid",
            ),
            top_k, "hybrid",
        )
        ranks.append(
            {
                "query_id": item["query_id"],
                "target": target,
                "vector_rank": vec_ids.index(target) + 1 if target in vec_ids else None,
                "hybrid_rank": hyb_ids.index(target) + 1 if target in hyb_ids else None,
                "slot_device_id": devices[0] if len(devices) == 1 else None,
                "slot_fault_code": fault_code,
                "slot_device_type": device_type,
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
    if not cases_data:
        raise ValueError("Tool selection evaluation requires nonempty cases")
    _require_unique_ids(cases_data, "case_id")
    results_by_version: dict[str, dict[str, Any]] = {}
    previous: set[str] | None = None
    all_modes: Counter[str] = Counter()
    is_remote = str(getattr(llm_client, "mode", "")).startswith("openai_compatible")

    for version in ("v0_baseline", "v1_refined", "v2_final"):
        bundle = load_prompt_bundle(settings.prompts_dir, version)

        def _eval_one(case: dict[str, Any], b: dict[str, Any] = bundle) -> dict[str, Any]:
            user_msg = str(case["user_message"])
            # 生产口径（59）：先合并槽位，控制守卫在模型之前拦截，
            # decide_tool 与 validate_decision 用同一组合并后槽位。
            eff_device, eff_code = _production_slots(case)
            control = detect_control_intent(user_msg)
            if control.is_control_intent:
                decision = ToolDecision(
                    action="block_control_intent",
                    arguments={
                        "category": control.category,
                        "matched_text": control.matched_text,
                    },
                    rationale="前置只读边界守卫识别到设备控制或写入意图。",
                    model_mode="control_guard",
                )
            else:
                decision = llm_client.decide_tool(
                    prompt_bundle=b,
                    user_message=user_msg,
                    active_device_id=eff_device,
                    active_fault_code=eff_code,
                    rolling_summary="",
                    recent_messages=[],
                )
            executable_tool, executable_args = validate_decision(
                decision, eff_device, eff_code
            )
            expected_args = _expected_arguments(case, eff_device, eff_code)
            tool_correct = executable_tool == case["expected_tool"]
            params_correct = tool_correct and _arguments_correct(
                executable_tool, executable_args, expected_args
            )
            return {
                "case_id": case["case_id"],
                "user_message": user_msg,
                "expected": case["expected_tool"],
                "raw_action": decision.action,
                "executable_tool": executable_tool,
                "actual": executable_tool,
                "arguments": executable_args,
                "expected_arguments": expected_args,
                "tool_correct": tool_correct,
                "params_correct": params_correct,
                "correct": params_correct,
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
        # 准确率按工具名+参数双对计（60）；纯模型口径排除守卫与离线路由（61）。
        errors = [row for row in decisions if not row["correct"]]
        tool_errors = [row for row in decisions if not row["tool_correct"]]
        raw_errors = [row for row in decisions if row["raw_action"] != row["expected"]]
        model_rows = [row for row in decisions if row["model_mode"] not in _NON_MODEL_MODES]
        model_errors = [row for row in model_rows if not row["correct"]]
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
            "tool_only_error_count": len(tool_errors),
            "tool_only_accuracy_pct": round(
                (total - len(tool_errors)) / max(total, 1) * 100.0, 2
            ),
            "raw_error_count": raw_err_cnt,
            "raw_accuracy_pct": round((total - raw_err_cnt) / max(total, 1) * 100.0, 2),
            "validation_demoted_count": demoted_count,
            "model_only_total": model_total,
            "model_only_correct": model_correct,
            "model_only_error_count": len(model_errors),
            "model_only_accuracy_pct": (
                round(model_correct / model_total * 100.0, 2) if model_total else None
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
            "三版均回放相同用例，按生产槽位合并与控制守卫口径，经 validate_decision "
            "校验后以工具名+参数双对计分；纯模型准确率排除 control_guard 与离线路由，"
            "无模型决策时为 null，不拿离线结果冒充模型门槛。"
        ),
        "iterations": results_by_version,
    }
