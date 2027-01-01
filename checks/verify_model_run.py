"""核对正式评测里的真实模型分母。只读取报告，不参与路由或评分。"""

import argparse
import json
from collections import Counter
from pathlib import Path

CASES = Path(__file__).resolve().parents[1] / "data" / "tool_selection_regression_80.json"


def verify(report: dict, cases: list[dict]) -> list[str]:
    model = report["runtime"]["llm_mode"]
    if not model.startswith("openai_compatible:"):
        raise ValueError("报告没有使用远程模型")
    ids = {case["case_id"] for case in cases}
    if len(cases) != 80 or len(ids) != 80:
        raise ValueError("需要完整的80条工具回归用例")
    results = report["tool_selection_regression_80"]
    summaries = []
    guard_ids = None
    for version in ("v0_baseline", "v1_refined", "v2_final"):
        row = results["iterations"][version]
        modes = row["case_modes"]
        counts = Counter(modes.values())
        if set(modes) != ids or row["total_cases"] != len(cases):
            raise ValueError(f"{version} 的用例编号或数量不完整")
        if counts != row["mode_counts"] or counts != {model: 72, "control_guard": 8}:
            raise ValueError(f"{version} 应有72条模型决策和8条控制拦截，实际为 {dict(counts)}")
        guards = {cid for cid, mode in modes.items() if mode == "control_guard"}
        if guard_ids is not None and guards != guard_ids:
            raise ValueError("三个版本的控制拦截用例不同")
        guard_ids = guards
        if row["fallback_count"] or row["model_only_total"] != counts[model]:
            raise ValueError(f"{version} 存在离线降级或模型分母不符")
        errors = row["errors"]
        if len({e["case_id"] for e in errors}) != row["error_count"] or len(errors) != row["error_count"]:
            raise ValueError(f"{version} 错例数量与明细不符")
        failed = sum(modes[e["case_id"]] == model for e in errors)
        correct = counts[model] - failed
        rate = round(100 * correct / counts[model], 2)
        if (correct, rate) != (row["model_only_correct"], row["model_only_accuracy_pct"]):
            raise ValueError(f"{version} 模型得分与逐条记录不符")
        summaries.append(f"{version}  {correct}/{counts[model]}  {rate:.2f}%")
    if report["core_checks_passed"] is not True:
        raise ValueError("原评测未通过全部门槛")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="scripts/run_eval.py 生成的 metrics.json")
    args = parser.parse_args()
    try:
        summaries = verify(json.loads(args.report.read_bytes()), json.loads(CASES.read_bytes()))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print("\n".join(summaries))


if __name__ == "__main__":
    main()
