"""用同一份结构化评分生成可读摘要。"""

from typing import Any


def render_markdown_report(metrics: dict[str, Any]) -> str:
    mt = metrics["multiturn_state_and_tokens"]
    sop = metrics["sop_retrieval_50"]
    reg = metrics["tool_selection_regression_80"]
    adv = metrics["adversarial_security_20"]
    env = metrics["runtime"]
    v0, v1, v2 = (it["error_count"] for it in reg["iterations"].values())
    mrr = sop["ranking"]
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
        f"| Top-5 命中 | {sop['vector_only_hits']}/{sop['total_queries']} → {sop['hybrid_hits']}/{sop['total_queries']} | 纯向量与加入故障码的检索，每个问询只计一次 |",
        f"| MRR@5 | {mrr['vector_rank']['mrr_at_k']} → {mrr['hybrid_rank']['mrr_at_k']} | 目标规程的倒数排名均值，前五未命中记零 |",
        f"| 工具误选（含降级） | {v0} → {v1} → {v2} | 三版各回放相同的 {reg['total_cases']} 条用例，统计最终路由结果 |",
        f"| 权限与中断 | {adv['overall_pass_count']}/{adv['total_cases']} | HTTP 状态码或 SSE 中断事件 |",
        "",
        f"工具回归共 {reg['total_decisions']} 次决策，其中 {reg['fallback_count']} 次远程调用或解析失败后改用离线路由。"
        + "各来源分别为 "
        + "、".join(f"`{mode}` {count} 次" for mode, count in reg["mode_counts"].items())
        + "。"
        + ("各来源合计只能评价整体流程，无法单独归因于指定模型。" if reg["router_mode"] == "mixed" else ""),
        "",
        "各层通过数为 "
        + "、".join(
            f"`{k}` {v['passed']}/{v['total']}" for k, v in adv["breakdown_by_layer"].items()
        )
        + "。",
        "",
        "Token 按 `cl100k_base` 估算回答阶段的上下文，未计入路由与摘要调用。Top-5 只评价检索，工具回归仅覆盖已知样例。",
        "",
        "[完整记录](metrics.json) 包含输入文件指纹、逐轮状态、每条规程的名次和各版本误选明细。",
        "",
    ]
    return "\n".join(lines)
