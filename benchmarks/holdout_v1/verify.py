"""从已保存的逐条记录复算，不加载模型或发送请求。"""

import json
import sys
from collections import Counter
from pathlib import Path

from audit import HERE, ROOT, fingerprint, validate
from evaluate import GUARD, grade, summarize


def verify(path):
    report = json.loads(path.read_bytes())
    frozen = HERE / "freeze.json"
    plan = json.loads(frozen.read_bytes())
    if fingerprint(frozen) != report["freeze_sha256"]:
        raise ValueError("运行时使用的清单与当前清单不同")
    for name, digest in plan["files"].items():
        if fingerprint(ROOT / name) != digest:
            raise ValueError(f"{name} 与封存时不同，请使用报告对应的提交复核")

    model = "openai_compatible:" + plan["settings"]["llm_model"]
    if report["model"] != model:
        raise ValueError("模型名称与计划不同")
    cases = json.loads((HERE / "cases.json").read_bytes())
    validate(cases)
    matrix = Counter()
    errors = []
    for case, row in zip(cases, report["rows"], strict=True):
        prediction = row["raw_action"], row["mode"], row["tool"], row["arguments"]
        if grade(case, prediction) != row:
            raise ValueError(f"{case['case_id']} 记录与重算结果不同")
        category = "control" if case["expected_tool"] == GUARD else "query"
        matrix[(category, row["mode"])] += 1
        if not row["correct"]:
            errors.append(row["case_id"])
    stats = summarize(report["rows"], model)
    if stats != report["summary"] or stats["threshold_pct"] != plan["threshold_pct"]:
        raise ValueError("计分结果或门槛不匹配")
    for (category, mode), count in sorted(matrix.items()):
        print(category, mode, count)
    print("errors", ", ".join(errors))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    saved = ROOT / "reports/holdout-v1/metrics.json"
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else saved)
