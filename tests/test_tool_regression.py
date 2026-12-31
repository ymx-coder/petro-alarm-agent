"""回放三个版本的工具描述，核对离线路由结果。"""

from __future__ import annotations

import json
from pathlib import Path

from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM
from petro_alarm_agent.agent.prompts import load_prompt_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_tool_routing_across_prompt_versions() -> None:
    cases = json.loads(
        (PROJECT_ROOT / "data" / "tool_selection_regression_80.json").read_text(encoding="utf-8")
    )
    assert len(cases) == 80
    llm = OfflineSchemaRouterLLM()

    accuracies: dict[str, float] = {}
    for version in ("v0_baseline", "v1_refined", "v2_final"):
        bundle = load_prompt_bundle(PROJECT_ROOT / "prompts", version)
        correct = 0
        for case in cases:
            decision = llm.decide_tool(
                prompt_bundle=bundle,
                user_message=str(case["user_message"]),
                active_device_id=case["active_device_id"],
                active_fault_code=case["active_fault_code"],
                rolling_summary="",
                recent_messages=[],
            )
            if decision.action == case["expected_tool"]:
                correct += 1
        accuracies[version] = correct / len(cases)

    # 更清晰的工具描述（v2_final）在无开关 TF-IDF 相似度匹配下不应劣于模糊基线（v0_baseline）
    assert accuracies["v2_final"] >= accuracies["v0_baseline"]
    assert accuracies["v2_final"] >= 0.70
