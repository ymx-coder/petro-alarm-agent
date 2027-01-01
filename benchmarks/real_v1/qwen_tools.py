"""用本地 Qwen3-8B 重放已公开的 holdout_v1 合成题，保留原判分口径。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = ROOT / "benchmarks/holdout_v1"
FREEZE_SHA256 = "c66bb10488c17d58542f699d95314c11384332cb479db3ab14888c56229504be"
DEFAULT_URL = "http://host.docker.internal:28423/v1"
WORKERS = 4


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_freeze():
    frozen = HOLDOUT / "freeze.json"
    if fingerprint(frozen) != FREEZE_SHA256:
        raise ValueError("holdout_v1 冻结清单已变更")
    plan = json.loads(frozen.read_bytes())
    files = plan["files"]
    if len(files) != 44:
        raise ValueError("冻结文件数量应为 44")
    for name, digest in files.items():
        if fingerprint(ROOT / name) != digest:
            raise ValueError(f"冻结文件校验失败 {name}")
    return plan


def local_url() -> str:
    url = os.environ.get("LLM_BASE_URL", DEFAULT_URL).rstrip("/")
    if url == DEFAULT_URL:
        return url
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    # 也允许同一 Docker 网络内的服务名。
    if not (
        parsed.port
        and url == f"http://{host}:{parsed.port}/v1"
        and re.fullmatch(r"[a-z][a-z0-9_-]*", host)
    ):
        raise ValueError("LLM_BASE_URL 应使用本机默认地址或 http://容器服务名:端口/v1")
    return url


def main(output: Path) -> int:
    if output.exists():
        raise FileExistsError("请保留已有结果，重跑需指定新文件")
    plan = check_freeze()
    # 校验后再导入原始评测。audit 将同一份已校验的 src 放入模块搜索路径。
    sys.path.insert(0, str(HOLDOUT))
    from audit import validate
    from evaluate import grade, predict, summarize

    from petro_alarm_agent.adapters import create_llm_client
    from petro_alarm_agent.agent import load_prompt_bundle
    from petro_alarm_agent.config import Settings
    from petro_alarm_agent.evaluation.ranking import _production_slots

    cases = json.loads((HOLDOUT / "cases.json").read_bytes())
    validate(cases)
    # 仅替换原计划的模型、服务地址和超时。关闭 .env 及凭据继承。
    expected = {
        **plan["settings"],
        "llm_model": "Qwen3-8B",
        "llm_base_url": local_url(),
        "llm_timeout_seconds": 120.0,
    }
    configured = {key: os.environ.get(key.upper(), value) for key, value in expected.items()}
    configured["llm_base_url"] = expected["llm_base_url"]
    settings = Settings(_env_file=None, llm_api_key="", **configured)
    for key, value in expected.items():
        if getattr(settings, key) != value:
            raise ValueError(f"Qwen3-8B 复跑配置不符 {key}")
    bundle = load_prompt_bundle(settings.prompts_dir, settings.prompt_version)
    if bundle != json.loads((ROOT / "prompts/v2_final.json").read_bytes()):
        raise ValueError("实际加载的提示词与冻结的 v2_final 不符")
    client = create_llm_client(settings)
    if client.mode != "openai_compatible:Qwen3-8B":
        raise ValueError("未启用 Qwen3-8B 模型客户端")

    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = [(c["user_message"], *_production_slots(c)) for c in cases]
    started = datetime.now(UTC)
    print(f"{client.mode}  冻结校验 44/44  并发 {WORKERS}  题数 {len(cases)}", flush=True)
    predictions = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, prediction in enumerate(pool.map(lambda x: predict(client, bundle, *x), inputs), 1):
            predictions.append(prediction)
            if i % 10 == 0 or i == len(cases):
                print(f"已完成 {i}/{len(cases)}", flush=True)

    rows = [grade(c, p) for c, p in zip(cases, predictions, strict=True)]
    summary = summarize(rows, client.mode)
    fallbacks = [r["case_id"] for r in rows if r["mode"] not in {client.mode, "control_guard"}]
    passed = summary["meets_85"] and not fallbacks
    result = {
        "protocol": "holdout_v1_qwen3_8b_replay",
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "freeze_sha256": FREEZE_SHA256,
        "files": plan["files"],
        "runner_sha256": fingerprint(Path(__file__)),
        "model": client.mode,
        "settings": expected,
        "workers": WORKERS,
        "fallback_count": len(fallbacks),
        "fallback_case_ids": fallbacks,
        "passed": passed,
        "summary": summary,
        "rows": rows,
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"回退 {len(fallbacks)}  通过 {passed}  结果 {output}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("用法 python benchmarks/real_v1/qwen_tools.py /out/qwen_tools.json")
    raise SystemExit(main(Path(sys.argv[1])))
