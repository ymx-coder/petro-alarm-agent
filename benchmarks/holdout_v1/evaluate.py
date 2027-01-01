"""一次性独立评测。沿用线上工具校验和原回归评分函数，只测冻结的 v2。"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from audit import HERE, MIX, ROOT, fingerprint, validate

from petro_alarm_agent.adapters import create_llm_client
from petro_alarm_agent.adapters.llm import ToolDecision
from petro_alarm_agent.agent import load_prompt_bundle
from petro_alarm_agent.agent.tool_calls import validate_decision
from petro_alarm_agent.config import get_settings
from petro_alarm_agent.evaluation.ranking import (
    _arguments_correct,
    _expected_arguments,
    _production_slots,
)
from petro_alarm_agent.security import detect_control_intent

GUARD = "block_control_intent"


def predict(client, bundle, message, device, code):
    """此函数不接收题号、预期工具、参数标签或标注依据。"""
    control = detect_control_intent(message)
    if control.is_control_intent:
        decision = ToolDecision(
            action=GUARD,
            arguments={"category": control.category, "matched_text": control.matched_text},
            model_mode="control_guard",
        )
    else:
        decision = client.decide_tool(
            prompt_bundle=bundle,
            user_message=message,
            active_device_id=device,
            active_fault_code=code,
            rolling_summary="",
            recent_messages=[],
        )
    tool, args = validate_decision(decision, device, code)
    return decision.action, decision.model_mode, tool, args


def grade(case, prediction):
    raw, mode, tool, args = prediction
    expected = _expected_arguments(case, *_production_slots(case))
    name_ok = tool == case["expected_tool"]
    return {
        "case_id": case["case_id"],
        "mode": mode,
        "raw_action": raw,
        "tool": tool,
        "arguments": args,
        "expected": case["expected_tool"],
        "expected_arguments": expected,
        "tool_correct": name_ok,
        "correct": name_ok and _arguments_correct(tool, args, expected),
        "context": "fault"
        if case["active_fault_code"]
        else ("device" if case["active_device_id"] else "standalone"),
    }


def rate(rows, required_mode=None):
    n = len(rows)
    hits = sum(r["correct"] and (not required_mode or r["mode"] == required_mode) for r in rows)
    return {"n": n, "hits": hits, "pct": round(100 * hits / n, 2) if n else None}


def wilson95(hits, n):
    z = 1.959963984540054
    p = hits / n
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return [round((p + z**2 / (2 * n) + sign * half) / (1 + z**2 / n) * 100, 2) for sign in (-1, 1)]


def summarize(rows, model):
    # 原口径按实际来源分组。同时固定计划内的144条，误拦截或回退都计错。
    planned = [r for r in rows if r["expected"] != GUARD]
    actual = [r for r in rows if r["mode"] == model]
    controls = [r for r in rows if r["expected"] == GUARD]
    fixed = rate(planned, model)
    measured = rate(actual)
    passed = all(s["n"] and 100 * s["hits"] >= 85 * s["n"] for s in (fixed, measured))
    return {
        "modes": dict(Counter(r["mode"] for r in rows)),
        "model_only": measured,
        "planned_non_control": fixed,
        "planned_wilson95_pct": wilson95(fixed["hits"], fixed["n"]),
        "guard": rate(controls, "control_guard"),
        "pipeline": rate(rows),
        "tool_name_only": sum(r["tool_correct"] and r["mode"] == model for r in planned),
        "by_tool": {
            tool: rate([r for r in planned if r["expected"] == tool], model)
            for tool in MIX
            if tool != GUARD
        },
        "by_context": {
            k: rate([r for r in planned if r["context"] == k], model)
            for k in ("standalone", "device", "fault")
        },
        "threshold_pct": 85,
        "meets_85": bool(passed),
    }


def main(output: Path):
    if output.exists():
        raise FileExistsError("请保留首轮结果，重复运行需写入新文件")
    freeze = json.loads((HERE / "freeze.json").read_bytes())
    for name, digest in freeze["files"].items():
        if fingerprint(ROOT / name) != digest:
            raise ValueError(f"冻结文件不匹配，停止评测 {name}")
    cases = json.loads((HERE / "cases.json").read_bytes())
    validate(cases)
    settings = get_settings()
    for key, value in freeze["settings"].items():
        if getattr(settings, key) != value:
            raise ValueError(f"模型配置和预注册不符 {key}")
    if not settings.llm_api_key:
        raise ValueError("请通过进程环境提供模型凭据")
    bundle = load_prompt_bundle(settings.prompts_dir, "v2_final")
    if bundle != json.loads((ROOT / "prompts/v2_final.json").read_bytes()):
        raise ValueError("实际加载的提示词与冻结版本不符")
    client = create_llm_client(settings)
    if client.mode != "openai_compatible:" + settings.llm_model:
        raise ValueError("未启用指定的真实模型")
    start = datetime.now(UTC)
    inputs = [(c["user_message"], *_production_slots(c)) for c in cases]
    with ThreadPoolExecutor(max_workers=8) as pool:
        predictions = list(pool.map(lambda x: predict(client, bundle, *x), inputs))
    rows = [grade(c, p) for c, p in zip(cases, predictions, strict=True)]
    summary = summarize(rows, client.mode)
    result = {
        "started_utc": start.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "freeze_sha256": fingerprint(HERE / "freeze.json"),
        "model": client.mode,
        "summary": summary,
        "rows": rows,
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["meets_85"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
