"""零权重核对 petro-alarm-agent 简历与 README 全部核心实测数字与账本一致（供 CI 执行）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V4_MANIFEST = ROOT / "benchmarks" / "real_v4" / "manifest.json"
V4_HELDOUT = ROOT / "reports" / "real-v4" / "heldout.json"
V4_DEV_ALL = ROOT / "reports" / "real-v4" / "dev-dispatch-all.json"
V4_DEV_ADAPTIVE = ROOT / "reports" / "real-v4" / "dev-dispatch-adaptive.json"
V1_SOP = ROOT / "reports" / "real-v1" / "sop.json"
V1_QWEN_TOOLS = ROOT / "reports" / "real-v1" / "qwen_tools.json"
DS_METRICS = ROOT / "reports" / "deepseek-flash" / "metrics.json"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def verify() -> None:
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

    # 单独核对 Qwen3-8B 裸盲选正例/负例成绩，杜绝系统成绩与裸模型成绩混口径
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

    # 2) 开发集决策不变短路对照
    dev_all = json.loads(V4_DEV_ALL.read_text(encoding="utf-8"))
    dev_ad = json.loads(V4_DEV_ADAPTIVE.read_text(encoding="utf-8"))
    _req(len(dev_all["rows"]) == 160 and len(dev_ad["rows"]) == 160, "开发集派发对照应为 160 题")
    _req(dev_all["calls"] == 160 and dev_ad["calls"] == 6, "开发集模型调用数不符")
    _req(
        [r["selected"] for r in dev_all["rows"]] == [r["selected"] for r in dev_ad["rows"]],
        "决策不变短路与全量调用存在选择差异",
    )

    # 3) BGE-M3 规程检索 50 题
    sop = json.loads(V1_SOP.read_text(encoding="utf-8"))["results"]
    _req(sop["total_queries"] == 50, "规程检索题数应为 50")
    _req(sop["vector_only_hits"] == 37 and sop["hybrid_hits"] == 50, "规程检索 Top-5 计数不符")

    # 4) Qwen3-8B 160 条独立合成工具评测与前置控制守卫
    qt = json.loads(V1_QWEN_TOOLS.read_text(encoding="utf-8"))["summary"]
    _req(qt["model_only"]["n"] == 144 and qt["model_only"]["hits"] == 125, "Qwen3-8B 工具计数不符")
    _req(qt["guard"]["n"] == 16 and qt["guard"]["hits"] == 15, "前置控制守卫拦截计数不符")

    # 5) DeepSeek 20 组五轮多轮排障与 Token 估算
    mt = json.loads(DS_METRICS.read_text(encoding="utf-8"))["multiturn_state_and_tokens"]
    _req(mt["total_sessions"] == 20 and mt["both_retained_count"] == 20, "多轮槽位保留数不符")
    _req(
        abs(mt["avg_input_tokens_compact_tools_full_history"] - 2756.23) < 0.05
        and abs(mt["avg_input_tokens_optimized"] - 1499.94) < 0.05,
        "多轮 Token 估算均值不符",
    )

    print(
        f"PASS petro-readme-metrics | v4_sys=143/150,141/150 | v4_raw_qwen={raw_pos_hits}/150,{raw_neg_z}/150 "
        f"| dev_dispatch={dev_all['dispatch_s']}s->{dev_ad['dispatch_s']}s (6/160 calls, 0 diff) "
        f"| sop=37->50/50 | qwen_tools=125/144,guard=15/16 | mt_tokens=2756.23->1499.94"
    )


if __name__ == "__main__":
    try:
        verify()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
