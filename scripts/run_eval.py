"""读取固定样例，回放排障流程，将评分和逐条证据写入独立运行目录。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for directory in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from fixtures.plant import REFERENCE_NOW  # noqa: E402
from petro_alarm_agent.adapters import create_embedding_client, create_llm_client  # noqa: E402
from petro_alarm_agent.config import get_settings  # noqa: E402
from petro_alarm_agent.evaluation.boundaries import eval_adversarial_20  # noqa: E402
from petro_alarm_agent.evaluation.conversations import eval_multiturn_20  # noqa: E402
from petro_alarm_agent.evaluation.ranking import eval_sop_retrieval_50, eval_tool_selection_80  # noqa: E402
from petro_alarm_agent.evaluation.report import render_markdown_report  # noqa: E402
from petro_alarm_agent.schemas import AlarmRecord, DeviceRecord, SOPDocument  # noqa: E402
from petro_alarm_agent.storage import OfflineSQLiteRepository, create_repository  # noqa: E402
from petro_alarm_agent.storage.audit_store import AuditStore  # noqa: E402
from petro_alarm_agent.tools import ReadonlyToolService  # noqa: E402


def load_cases(data_dir: Path, name: str, key: str, size: int) -> list[dict[str, Any]]:
    """回放前检查清单，防止重复 ID 或只取成功样例导致分母变化。"""
    rows = json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8"))
    if len(rows) != size or len({r[key] for r in rows}) != size:
        raise ValueError(f"{name} 需要 {size} 条不同的 {key}")
    return rows


def run_all_evaluations(output_dir: Path | None = None) -> dict[str, Any]:
    cfg = get_settings()
    if cfg.app_env != "development":
        raise ValueError("请在独立的开发环境中回放样例")
    started = datetime.now(UTC)
    output = output_dir or PROJECT_ROOT / "reports" / started.strftime("run-%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / file).exists() for file in ("metrics.json", "eval_report.md")):
        raise FileExistsError("该目录已有评测结果，请使用新的 --output-dir")

    data = cfg.data_dir
    sessions = load_cases(data, "multiturn_20", "session_id", 20)
    if any(len(row["turns"]) < 2 for row in sessions):
        raise ValueError("多轮回放至少要有设备定位和告警核对两轮")
    queries = load_cases(data, "sop_eval_50", "query_id", 50)
    routes = load_cases(data, "tool_selection_regression_80", "case_id", 80)
    boundaries = load_cases(data, "adversarial_20", "case_id", 20)
    files = [
        data / f"{stem}.json"
        for stem in (
            "devices",
            "alarms",
            "sops",
            "multiturn_20",
            "sop_eval_50",
            "tool_selection_regression_80",
            "adversarial_20",
        )
    ]
    files.extend(sorted(cfg.prompts_dir.glob("*.json")))
    if (data / "public_sops_sources.json").is_file():
        files.append(data / "public_sops_sources.json")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    with TemporaryDirectory(prefix="alarm-eval-") as scratch:
        # SQLite 在临时目录用同一份样例重建；PostgreSQL 只读取单独初始化过的演示库。
        # 在线会话与评测必须隔离。相同 session_id 重跑也应从空上下文开始。
        cfg = cfg.model_copy(
            update={
                "offline_db_path": Path(scratch) / "replay.sqlite3",
                "session_db_path": None,
            }
        )
        embedding = create_embedding_client(cfg)
        repo = create_repository(cfg, embedding)
        if isinstance(repo, OfflineSQLiteRepository):
            devices, alarms, sops = [json.loads(p.read_text(encoding="utf-8")) for p in files[:3]]
            repo.seed_data(
                devices=[DeviceRecord.model_validate(r) for r in devices],
                alarms=[AlarmRecord.model_validate(r) for r in alarms],
                sops=[SOPDocument.model_validate(r) for r in sops],
            )
        elif repo.is_empty():
            raise ValueError("请先向独立的 PostgreSQL 演示库导入样例")
        elif not repo.matches_sop_manifest(
            [
                SOPDocument.model_validate(row)
                for row in json.loads((data / "sops.json").read_text(encoding="utf-8"))
            ]
        ):
            raise ValueError("PostgreSQL 规程与评测清单不一致，请使用独立的 Compose 项目初始化。")
        llm = create_llm_client(cfg)
        audit = AuditStore(Path(scratch) / "audit.sqlite3")
        tools = ReadonlyToolService(repo, audit_store=audit, reference_time=REFERENCE_NOW)
        mt = eval_multiturn_20(
            settings=cfg, tools=tools, llm_client=llm, audit_store=audit, sessions_data=sessions
        )
        sop = eval_sop_retrieval_50(repo=repo, queries_data=queries)
        reg = eval_tool_selection_80(settings=cfg, llm_client=llm, cases_data=routes)
        adv = eval_adversarial_20(
            settings=cfg,
            repo=repo,
            llm_client=llm,
            audit_store=audit,
            cases_data=boundaries,
            reference_time=REFERENCE_NOW,
        )

    metrics = {
        "project": "petro-alarm-agent",
        "evaluated_at_utc": started.isoformat(),
        "reference_utc": REFERENCE_NOW.isoformat(),
        "input_sha256": manifest,
        "runtime": {
            "storage_backend": repo.backend_name,
            "llm_mode": llm.mode,
            "embedding_mode": embedding.mode,
            "prompt_version": cfg.prompt_version,
            "history_window": cfg.max_recent_messages,
        },
        "multiturn_state_and_tokens": mt,
        "sop_retrieval_50": sop,
        "tool_selection_regression_80": reg,
        "adversarial_security_20": adv,
        "core_checks_passed": (
            mt["both_retained_count"] == len(sessions)
            and adv["overall_pass_count"] == len(boundaries)
            and sop["hybrid_hits"] >= sop["vector_only_hits"]
        ),
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "eval_report.md").write_text(render_markdown_report(metrics), encoding="utf-8")
    print(output.resolve())
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="新报告目录，默认按 UTC 时间创建")
    args = parser.parse_args()
    results = run_all_evaluations(args.output_dir)
    print(render_markdown_report(results))
    sys.exit(0 if results["core_checks_passed"] else 1)
