"""零权重核对 petro-alarm-agent README.md 全部核心实测数字与各 JSON 账本严格一致（供 CI 执行）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
V4_MANIFEST = ROOT / "benchmarks" / "real_v4" / "manifest.json"
V4_HELDOUT = ROOT / "reports" / "real-v4" / "heldout.json"
V4_DEV_ALL = ROOT / "reports" / "real-v4" / "dev-dispatch-all.json"
V4_DEV_ADAPTIVE = ROOT / "reports" / "real-v4" / "dev-dispatch-adaptive.json"
V1_SOP = ROOT / "reports" / "real-v1" / "sop.json"
V1_QWEN_TOOLS = ROOT / "reports" / "real-v1" / "qwen_tools.json"
V1_INCIDENTS = ROOT / "reports" / "real-v1" / "incidents.json"
V2_HELDOUT = ROOT / "reports" / "real-v2" / "heldout.json"
HOLDOUT_V1 = ROOT / "reports" / "holdout-v1" / "metrics.json"
DS_METRICS = ROOT / "reports" / "deepseek-flash" / "metrics.json"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _req_in_readme(readme_text: str, token: str, label: str) -> None:
    _req(token in readme_text, f"README.md 缺少或与账本不一致的指标 [{label}]: 期望包含 {token!r}")


def verify(*, readme_path: Path | None = None) -> None:
    readme_file = readme_path or README_PATH
    _req(readme_file.is_file(), f"缺少 README 文件: {readme_file}")
    readme_text = readme_file.read_text(encoding="utf-8")

    # 1) real-v4 300 题冻结独立集：系统成绩与 Qwen3-8B 裸盲选成绩分开核对
    manifest = json.loads(V4_MANIFEST.read_text(encoding="utf-8"))
    pos_ids = set(manifest["positive"])
    neg_ids = set(manifest["negative"])
    v4 = json.loads(V4_HELDOUT.read_text(encoding="utf-8"))
    s2 = v4["stats"]["v2"]
    s4 = v4["stats"]["v4"]
    _req(s2["correct"] == 144 and s2["positive"] == 150, "v2 正例选证计数不符")
    _req(s2["rejected"] == 72 and s2["negative"] == 150, "v2 库外拒答计数不符")
    _req(s4["correct"] == 143 and s4["positive"] == 150, "v4 系统选证计数不符")
    _req(s4["rejected"] == 141 and s4["negative"] == 150, "v4 系统拒答计数不符")
    _req(s4["invalid"] == 0 and s4["both_85"] is True, "v4 达标或非法输出标志不符")

    rows = v4["rows"]
    _req(len(rows) == 300, f"heldout 应为 300 题，实际 {len(rows)}")
    raw_pos_hits = 0
    raw_neg_z = 0
    correct_reasons: dict[str, int] = {}
    for row in rows:
        reply = row["v4"]["reply"]
        order = row["v4"]["order"]
        if row["id"] in pos_ids:
            if row["v4"]["selected"] == row["id"]:
                reason = row["v4"]["reason"]
                correct_reasons[reason] = correct_reasons.get(reason, 0) + 1
            if reply in "ABCDE" and order["ABCDE".index(reply)] == row["id"]:
                raw_pos_hits += 1
        elif row["id"] in neg_ids:
            if reply == "Z":
                raw_neg_z += 1
        else:
            raise AssertionError(f"未知题号不在 manifest 中: {row['id']}")
    _req(raw_pos_hits == 100, f"Qwen3-8B 裸盲选正例应为 100/150，实际 {raw_pos_hits}")
    _req(raw_neg_z == 52, f"Qwen3-8B 裸盲选负例弃答应为 52/150，实际 {raw_neg_z}")

    _req(
        correct_reasons == {"agreement": 100, "independent_support": 43},
        f"v4 correct-positive reason counts differ: {correct_reasons}",
    )

    for token, label in (
        (f"{s2['correct']}/{s2['positive']}", "real-v4 v2 正例"),
        (f"{s2['correct'] / s2['positive'] * 100:.2f}%", "real-v4 v2 正例率"),
        (f"{s2['rejected']}/{s2['negative']}", "real-v4 v2 拒答"),
        (f"{s2['rejected'] / s2['negative'] * 100:.2f}%", "real-v4 v2 拒答率"),
        (f"{s2['top1']} / {s2['top5']}", "real-v4 v2 Top1/Top5"),
        (f"{s4['correct']}/{s4['positive']}", "real-v4 v4 正例"),
        (f"{s4['correct'] / s4['positive'] * 100:.2f}%", "real-v4 v4 正例率"),
        (f"{s4['rejected']}/{s4['negative']}", "real-v4 v4 拒答"),
        (f"{s4['rejected'] / s4['negative'] * 100:.2f}%", "real-v4 v4 拒答率"),
        (f"{s4['top1']} / {s4['top5']}", "real-v4 v4 Top1/Top5"),
        (f"{raw_pos_hits}/{s4['positive']}", "real-v4 裸盲选正例"),
        (f"{raw_neg_z}/{s4['negative']}", "real-v4 裸盲选负例"),
        (
            f"{correct_reasons['agreement']} 条为模型与证据一致、{correct_reasons['independent_support']} 条为证据独立支持",
            "real-v4 正例归因拆分",
        ),
    ):
        _req_in_readme(readme_text, token, label)

    # 2) 开发集决策不变短路对照
    dev_all = json.loads(V4_DEV_ALL.read_text(encoding="utf-8"))
    dev_ad = json.loads(V4_DEV_ADAPTIVE.read_text(encoding="utf-8"))
    _req(len(dev_all["rows"]) == 160 and len(dev_ad["rows"]) == 160, "开发集派发对照应为 160 题")
    _req(dev_all["calls"] == 160 and dev_ad["calls"] == 6, "开发集模型调用数不符")
    _req(
        [r["selected"] for r in dev_all["rows"]] == [r["selected"] for r in dev_ad["rows"]],
        "决策不变短路与全量调用存在选择差异",
    )
    for token, label in (
        (f"{dev_all['dispatch_s']:.2f} s", "real-v4 全量派发耗时"),
        (f"{dev_ad['dispatch_s']:.2f} s", "real-v4 短路派发耗时"),
        (f"模型调用从 {dev_all['calls']} 次降至 {dev_ad['calls']} 次", "real-v4 调用降幅"),
    ):
        _req_in_readme(readme_text, token, label)

    # 3) real-v1: BGE-M3 规程检索 50 题、Qwen3-8B 工具 160 条、公开事故 218 题
    sop = json.loads(V1_SOP.read_text(encoding="utf-8"))["results"]
    _req(sop["total_queries"] == 50, "规程检索题数应为 50")
    _req(sop["vector_only_hits"] == 37 and sop["hybrid_hits"] == 50, "规程检索 Top-5 计数不符")
    _req_in_readme(
        readme_text,
        f"{sop['vector_only_hits']}/{sop['total_queries']}和{sop['hybrid_hits']}/{sop['total_queries']}",
        "real-v1 BGE-M3 规程检索",
    )

    qt = json.loads(V1_QWEN_TOOLS.read_text(encoding="utf-8"))["summary"]
    _req(qt["model_only"]["n"] == 144 and qt["model_only"]["hits"] == 125, "Qwen3-8B 工具计数不符")
    _req(qt["guard"]["n"] == 16 and qt["guard"]["hits"] == 15, "前置控制守卫拦截计数不符")
    _req_in_readme(
        readme_text,
        f"{qt['model_only']['hits']}/{qt['model_only']['n']}（{qt['model_only']['pct']:.2f}%）",
        "real-v1 Qwen3-8B 工具决策",
    )

    inc = json.loads(V1_INCIDENTS.read_text(encoding="utf-8"))["summary"]
    _req(inc["count"] == 218, "real-v1 公开事故题数应为 218")
    _req(inc["tfidf"]["top5"] == 170 and inc["bge"]["top5"] == 164, "real-v1 检索 Top-5 计数不符")
    _req(inc["qwen"]["correct"] == 120, "real-v1 Qwen3-8B 选证计数不符")
    for token, label in (
        (f"{inc['tfidf']['top5']}/{inc['count']}", "real-v1 TF-IDF Top5"),
        (f"{inc['bge']['top5']}/{inc['count']}", "real-v1 BGE-M3 Top5"),
        (f"{inc['qwen']['correct']}/{inc['count']}", "real-v1 Qwen3-8B 选证"),
        (f"{inc['qwen']['accuracy_pct']:.2f}%", "real-v1 Qwen3-8B 选证率"),
    ):
        _req_in_readme(readme_text, token, label)

    # 4) real-v2 冻结复评（100 正例 + 20 负例）
    v2_sum = json.loads(V2_HELDOUT.read_text(encoding="utf-8"))["summary"]
    v2_base, v2_hyb = v2_sum["baseline"], v2_sum["hybrid"]
    _req(v2_base["correct"] == 77 and v2_base["positive_count"] == 100, "real-v2 基线正例不符")
    _req(v2_hyb["correct"] == 94 and v2_hyb["positive_count"] == 100, "real-v2 混合正例不符")
    _req(
        v2_base["negative_abstained"] == 2 and v2_hyb["negative_abstained"] == 10,
        "real-v2 负例拒答计数不符",
    )
    for token, label in (
        (f"{v2_hyb['correct']}/{v2_hyb['positive_count']}", "real-v2 混合正确"),
        (f"{v2_base['correct']}/{v2_base['positive_count']}", "real-v2 基线正确"),
        (f"{v2_base['top5']}/{v2_base['positive_count']}", "real-v2 基线 Top5"),
        (f"{v2_hyb['top5']}/{v2_hyb['positive_count']}", "real-v2 混合 Top5"),
        (
            f"{v2_base['negative_abstained']}/{v2_base['negative_count']}→"
            f"{v2_hyb['negative_abstained']}/{v2_hyb['negative_count']}",
            "real-v2 负例拒答变化",
        ),
        (f"{v2_base['mean_model_ms']:.1f}→{v2_hyb['mean_model_ms']:.1f}ms", "real-v2 平均耗时"),
    ):
        _req_in_readme(readme_text, token, label)

    # 5) holdout-v1 DeepSeek 独立 160 问询首跑
    ho = json.loads(HOLDOUT_V1.read_text(encoding="utf-8"))["summary"]
    _req(ho["model_only"]["hits"] == 141 and ho["model_only"]["n"] == 144, "holdout-v1 模型决策不符")
    _req(ho["guard"]["hits"] == 15 and ho["guard"]["n"] == 16, "holdout-v1 控制守卫不符")
    _req(ho["pipeline"]["hits"] == 156 and ho["pipeline"]["n"] == 160, "holdout-v1 全流程不符")
    for token, label in (
        (
            f"{ho['model_only']['hits']}/{ho['model_only']['n']}（{ho['model_only']['pct']:.2f}%）",
            "holdout-v1 模型单独决策",
        ),
        (
            f"{ho['guard']['hits']}/{ho['guard']['n']}（{ho['guard']['pct']:.2f}%）",
            "holdout-v1 控制请求拦截",
        ),
        (
            f"{ho['pipeline']['hits']}/{ho['pipeline']['n']}（{ho['pipeline']['pct']:.2f}%）",
            "holdout-v1 全流程工具选择",
        ),
    ):
        _req_in_readme(readme_text, token, label)

    # 6) DeepSeek 固定回归集（工具 80 + 多轮 20 + 规程 50 + 对抗 20）
    ds = json.loads(DS_METRICS.read_text(encoding="utf-8"))
    mt = ds["multiturn_state_and_tokens"]
    ts_v2 = ds["tool_selection_regression_80"]["iterations"]["v2_final"]
    ds_sop = ds["sop_retrieval_50"]
    adv = ds["adversarial_security_20"]
    _req(mt["total_sessions"] == 20 and mt["both_retained_count"] == 20, "多轮槽位保留数不符")
    _req(
        abs(mt["avg_input_tokens_compact_tools_full_history"] - 2756.23) < 0.05
        and abs(mt["avg_input_tokens_optimized"] - 1499.94) < 0.05,
        "多轮 Token 估算均值不符",
    )
    _req(ts_v2["model_only_correct"] == 72 and ts_v2["model_only_total"] == 72, "DeepSeek 模型决策不符")
    _req(ts_v2["correct_count"] == 80 and ts_v2["total_cases"] == 80, "DeepSeek 全流程不符")
    _req(adv["overall_pass_count"] == 20 and adv["total_cases"] == 20, "DeepSeek 对抗安全不符")
    for token, label in (
        (f"{ts_v2['model_only_correct']}/{ts_v2['model_only_total']}", "DeepSeek 模型单独决策"),
        (f"{ts_v2['correct_count']}/{ts_v2['total_cases']}", "DeepSeek 全流程工具选择"),
        (f"{mt['both_retained_count']}/{mt['total_sessions']}", "DeepSeek 多轮状态"),
        (
            f"{ds_sop['ranking']['vector_rank']['top1_hits']}/{ds_sop['total_queries']}",
            "DeepSeek 规程纯向量 Top1",
        ),
        (
            f"{ds_sop['ranking']['hybrid_rank']['top1_hits']}/{ds_sop['total_queries']}",
            "DeepSeek 规程混合 Top1",
        ),
        (f"{ds_sop['vector_only_hits']}/{ds_sop['total_queries']}", "DeepSeek 规程纯向量 Top5"),
        (f"{ds_sop['hybrid_hits']}/{ds_sop['total_queries']}", "DeepSeek 规程混合 Top5"),
        (f"{mt['avg_input_tokens_compact_tools_full_history']:.2f}", "DeepSeek 完整历史 Token"),
        (f"{mt['avg_input_tokens_optimized']:.2f}", "DeepSeek 压缩历史 Token"),
        (f"{mt['token_reduction_history_compaction_only_pct']:.2f}%", "DeepSeek Token 降幅"),
        (f"{adv['overall_pass_count']}/{adv['total_cases']}", "DeepSeek 权限与中断"),
    ):
        _req_in_readme(readme_text, token, label)

    print(
        f"PASS petro-readme-metrics | README={readme_file.name} "
        f"| v4_sys={s4['correct']}/{s4['positive']},{s4['rejected']}/{s4['negative']} "
        f"| v4_raw_qwen={raw_pos_hits}/{s4['positive']},{raw_neg_z}/{s4['negative']} "
        f"| dev_dispatch={dev_all['dispatch_s']:.2f}s->{dev_ad['dispatch_s']:.2f}s ({dev_ad['calls']}/{dev_all['calls']} calls, 0 diff) "
        f"| v1_inc={inc['qwen']['correct']}/{inc['count']} | v2={v2_hyb['correct']}/{v2_hyb['positive_count']} "
        f"| ho1={ho['model_only']['hits']}/{ho['model_only']['n']} "
        f"| sop={sop['vector_only_hits']}->{sop['hybrid_hits']}/{sop['total_queries']} "
        f"| qwen_tools={qt['model_only']['hits']}/{qt['model_only']['n']},guard={qt['guard']['hits']}/{qt['guard']['n']} "
        f"| mt_tokens={mt['avg_input_tokens_compact_tools_full_history']:.2f}->{mt['avg_input_tokens_optimized']:.2f}"
    )


if __name__ == "__main__":
    try:
        verify()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
