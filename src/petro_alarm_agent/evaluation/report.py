"""用同一份结构化评分生成可读摘要。"""

from typing import Any


def render_markdown_report(metrics: dict[str, Any]) -> str:
    mt = metrics["multiturn_state_and_tokens"]
    sop = metrics["sop_retrieval_50"]
    reg = metrics["tool_selection_regression_80"]
    adv = metrics["adversarial_security_20"]
    env = metrics["runtime"]
    iters = [reg["iterations"][version] for version in ("v0_baseline", "v1_refined", "v2_final")]
    v0, v1, v2 = (it["error_count"] for it in iters)
    v2_iter = reg["iterations"]["v2_final"]
    top_k = int(sop.get("top_k", 5))
    mrr = sop["ranking"]

    configured_mode = str(reg.get("configured_router_mode", env.get("llm_mode", "")))
    is_offline_configured = configured_mode == "offline_schema_router"
    if is_offline_configured:
        routing_summary = (
            f"工具回归共 {reg['total_decisions']} 次决策（当前配置为离线路由器 `{configured_mode}`，非远程回退）。"
        )
    else:
        routing_summary = (
            f"工具回归共 {reg['total_decisions']} 次决策，其中 {reg['fallback_count']} 次远程调用或解析失败后改用离线路由。"
        )
    routing_summary += (
        "各来源分别为 "
        + "、".join(f"`{mode}` {count} 次" for mode, count in reg["mode_counts"].items())
        + "。"
    )
    if reg["router_mode"] == "mixed":
        routing_summary += "各来源合计只能评价整体流程，排除 `control_guard` 与离线路由后的纯模型准确率单列于上表。"

    acc_parts = " → ".join(f"{it['accuracy_pct']}%" for it in iters)
    model_only_parts = " → ".join(
        f"{it['model_only_accuracy_pct']}%"
        if it.get("model_only_accuracy_pct") is not None
        else "N/A（无模型决策）"
        for it in iters
    )

    token_source = {
        "character_fallback_used": "Token 估算使用字符回退（character fallback）",
        "cl100k_base": "Token 按 cl100k_base 估算",
    }.get(env.get("token_estimate_mode"), "Token 估算方法未记录")

    lines = [
        "# 告警排查助手 · 回放结果",
        "",
        f"运行于 {metrics['evaluated_at_utc']}，按 {metrics['reference_utc']} 回放合成工况。",
        "",
        f"存储 `{env['storage_backend']}` · 路由配置 `{env['llm_mode']}` · 向量 `{env['embedding_mode']}` · 对话 `{env['prompt_version']}`",
        "",
        "| 检查项 | 实测 | 如何判断 |",
        "|---|---|---|",
        f"| 多轮保留 | {mt['both_retained_count']}/{mt['total_sessions']} 组 | 从第 2 轮开始逐轮检查设备号和故障码 |",
        f"| 每轮输入估算（仅历史压缩） | {mt['avg_input_tokens_compact_tools_full_history']} → {mt['avg_input_tokens_optimized']}，减少 {mt['token_reduction_history_compaction_only_pct']}% | {mt['total_turns']} 轮，同等精简工具字段下对照完整历史与摘要窗口 |",
        f"| 每轮输入估算（精简字段+摘要） | {mt['avg_input_tokens_full_ledger_full_history']} → {mt['avg_input_tokens_optimized']}，减少 {mt['token_reduction_full_optimization_pct']}% | {mt['total_turns']} 轮，完整台账+完整历史对照精简字段+摘要窗口 |",
        f"| Top-{top_k} 命中 | {sop['vector_only_hits']}/{sop['total_queries']} → {sop['hybrid_hits']}/{sop['total_queries']} | 纯向量与加入故障码的检索，每个问询只计一次 |",
        f"| MRR@{top_k} | {mrr['vector_rank']['mrr_at_k']} → {mrr['hybrid_rank']['mrr_at_k']} | 目标规程的倒数排名均值，前 {top_k} 未命中记零 |",
        f"| 工具误选（工具名+参数双对） | {v0} → {v1} → {v2}（总准确率 {acc_parts}） | 三版各回放相同的 {reg['total_cases']} 条用例，按生产槽位/守卫口径经 `validate_decision` 校验后计分（v2 降级 {v2_iter.get('validation_demoted_count', 0)} 条） |",
        f"| 模型路由准确率（排除 control_guard 与离线路由） | {model_only_parts} | 只衡量模型本身的决策；离线回放无模型决策时不报假准确率 |",
        f"| 权限与中断 | {adv['overall_pass_count']}/{adv['total_cases']} | HTTP 状态码或 SSE 中断事件 |",
        "",
        routing_summary,
        "",
        "各层通过数为 "
        + "、".join(
            f"`{k}` {v['passed']}/{v['total']}" for k, v in adv["breakdown_by_layer"].items()
        )
        + "。",
        "",
        f"{token_source}，未计入路由与摘要调用。Top-{top_k} 只评价检索，工具回归仅覆盖已知样例。",
        "",
        "[完整记录](metrics.json) 包含输入文件指纹、逐轮状态、每条规程的名次和各版本误选明细。",
        "",
    ]
    return "\n".join(lines)
