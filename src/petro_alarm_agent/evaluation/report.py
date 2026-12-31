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
        routing_summary += "各来源合计只能评价整体流程，排除 `control_guard` 后的模型路由准确率单列于上表。"

    acc_parts = " → ".join(f"{it['accuracy_pct']}%" for it in iters)
    model_only_parts = " → ".join(
        (
            f"{it.get('model_only_accuracy_pct', it['accuracy_pct'])}%"
            if it.get("model_only_total") != 0 else "N/A"
        )
        for it in iters
    )
    token_source = (
        "Token 估算已使用字符回退，可能混合 cl100k_base 与字符估算"
        if env.get("token_estimate_mode") == "character_fallback_used"
        else "Token 按 `cl100k_base` 估算"
    )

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
        f"| 工具误选（可执行校验后） | {v0} → {v1} → {v2}（总准确率 {acc_parts}） | 三版各回放相同的 {reg['total_cases']} 条用例，经 `validate_decision` 校验后计分（v2 降级 {v2_iter.get('validation_demoted_count', 0)} 条） |",
        f"| 配置路由器准确率（排除 control_guard 与远程降级） | {model_only_parts} | 只衡量配置路由器的独立决策；无样例记 N/A |",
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
        f"{token_source}，仅计回答阶段的上下文，未计入路由与摘要调用。Top-{top_k} 只评价检索，工具回归仅覆盖已知样例。",
        "",
        "[完整记录](metrics.json) 包含输入文件指纹、逐轮状态、每条规程的名次和各版本误选明细。",
        "",
    ]
    return "\n".join(lines)
