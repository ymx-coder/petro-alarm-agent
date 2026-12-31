"""读取固定样例，回放排障流程，将评分和逐条证据原子写入独立运行目录。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.resources as importlib_resources
import json
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for directory in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from fixtures.manifest import canonical_json_sha256  # noqa: E402
from fixtures.plant import REFERENCE_NOW  # noqa: E402
from petro_alarm_agent.adapters import create_embedding_client, create_llm_client  # noqa: E402
from petro_alarm_agent.agent.memory import is_token_estimate_fallback  # noqa: E402
from petro_alarm_agent.config import get_settings  # noqa: E402
from petro_alarm_agent.evaluation.boundaries import eval_adversarial_20  # noqa: E402
from petro_alarm_agent.evaluation.conversations import eval_multiturn_20  # noqa: E402
from petro_alarm_agent.evaluation.ranking import (  # noqa: E402
    eval_sop_retrieval_50,
    eval_tool_selection_80,
)
from petro_alarm_agent.evaluation.report import render_markdown_report  # noqa: E402
from petro_alarm_agent.schemas import AlarmRecord, DeviceRecord, SOPDocument  # noqa: E402
from petro_alarm_agent.storage import OfflineSQLiteRepository, create_repository  # noqa: E402
from petro_alarm_agent.storage.audit_store import AuditStore  # noqa: E402
from petro_alarm_agent.tools import ReadonlyToolService  # noqa: E402

MIN_HYBRID_HIT_RATE_PCT = 80.0
MIN_V2_TOOL_ACCURACY_PCT = 85.0


def _read_json_and_sha256(path: Path) -> tuple[Any, str]:
    """单次读取原始字节并同时计算 SHA-256 与解析 JSON，杜绝 TOCTOU 指纹失配。"""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), digest


def _atomic_write_text(path: Path, content: str) -> None:
    """使用同目录临时文件 + fsync + os.replace 原子落盘，避免中断产生半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_cases(rows: Any, name: str, key: str, size: int) -> list[dict[str, Any]]:
    """回放前检查清单，防止重复 ID 或只取成功样例导致分母变化。"""
    if not isinstance(rows, list) or len(rows) != size or len({r[key] for r in rows}) != size:
        raise ValueError(f"{name} 需要 {size} 条不同的 {key}")
    return rows


def load_cases(data_dir: Path, name: str, key: str, size: int) -> list[dict[str, Any]]:
    """兼容接口：读取并校验样例清单。"""
    rows, _ = _read_json_and_sha256(data_dir / f"{name}.json")
    return _validate_cases(rows, name, key, size)



def _snapshot_prompts(source: Path, target: Path, versions: set[str]) -> dict[str, str]:
    """Hash and copy the exact prompt bytes that the evaluation will read."""
    manifest = {}
    target.mkdir(parents=True, exist_ok=True)
    base = source.resolve()
    for version in sorted(versions):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", version):
            raise ValueError("非法提示词版本。")
        name = f"{version}.json"
        original = (base / name).resolve()
        if original.parent != base:
            raise ValueError("提示词资源路径无效。")
        if original.is_file():
            raw = original.read_bytes()
        else:
            bundled = importlib_resources.files("petro_alarm_agent").joinpath(
                "resources", "prompts", name
            )
            raw = bundled.read_bytes()
        # UTF-8 JSON parse now so fingerprints cannot describe unusable resources.
        json.loads(raw.decode("utf-8"))
        (target / name).write_bytes(raw)
        manifest[name] = hashlib.sha256(raw).hexdigest()
    return manifest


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
    manifest: dict[str, str] = {}

    # 一次性读入全部评测与数据文件，确保 SHA-256 指纹与实际评测输入逐字节一致
    devices_raw, manifest["devices.json"] = _read_json_and_sha256(data / "devices.json")
    alarms_raw, manifest["alarms.json"] = _read_json_and_sha256(data / "alarms.json")
    sops_raw, manifest["sops.json"] = _read_json_and_sha256(data / "sops.json")

    sessions_raw, manifest["multiturn_20.json"] = _read_json_and_sha256(data / "multiturn_20.json")
    sessions = _validate_cases(sessions_raw, "multiturn_20", "session_id", 20)
    if any(len(row["turns"]) < 2 for row in sessions):
        raise ValueError("多轮回放至少要有设备定位和告警核对两轮")

    queries_raw, manifest["sop_eval_50.json"] = _read_json_and_sha256(data / "sop_eval_50.json")
    queries = _validate_cases(queries_raw, "sop_eval_50", "query_id", 50)

    routes_raw, manifest["tool_selection_regression_80.json"] = _read_json_and_sha256(
        data / "tool_selection_regression_80.json"
    )
    routes = _validate_cases(routes_raw, "tool_selection_regression_80", "case_id", 80)

    boundaries_raw, manifest["adversarial_20.json"] = _read_json_and_sha256(
        data / "adversarial_20.json"
    )
    boundaries = _validate_cases(boundaries_raw, "adversarial_20", "case_id", 20)

    sources_path = data / "public_sops_sources.json"
    if sources_path.is_file():
        source_manifest, manifest[sources_path.name] = _read_json_and_sha256(sources_path)
        expected_hash = source_manifest.get("sops_sha256")
        if expected_hash and expected_hash != canonical_json_sha256(sops_raw):
            raise ValueError("公开规程与来源清单不匹配，请核对同一批完整文件。")

    device_records = [DeviceRecord.model_validate(r) for r in devices_raw]
    alarm_records = [AlarmRecord.model_validate(r) for r in alarms_raw]
    sop_records = [SOPDocument.model_validate(r) for r in sops_raw]

    with TemporaryDirectory(prefix="alarm-eval-") as scratch:
        prompt_snapshot = Path(scratch) / "prompts"
        manifest.update(
            _snapshot_prompts(
                cfg.prompts_dir, prompt_snapshot,
                {"v0_baseline", "v1_refined", "v2_final", cfg.prompt_version},
            )
        )
        # SQLite 在临时目录用同一份样例重建；PostgreSQL 只读取单独初始化过的演示库。
        # 在线会话与评测必须隔离。相同 session_id 重跑也应从空上下文开始。
        cfg = cfg.model_copy(
            update={
                "offline_db_path": Path(scratch) / "replay.sqlite3",
                "session_db_path": None,
                "prompts_dir": prompt_snapshot,
            }
        )
        embedding = create_embedding_client(cfg)
        repo = create_repository(cfg, embedding)
        if isinstance(repo, OfflineSQLiteRepository):
            repo.seed_data(devices=device_records, alarms=alarm_records, sops=sop_records)
        elif repo.is_empty():
            raise ValueError("请先向独立的 PostgreSQL 演示库导入样例")
        elif not repo.matches_data_manifest(
            devices=device_records, alarms=alarm_records, sops=sop_records
        ):
            raise ValueError(
                "PostgreSQL 中的 devices / alarms / sops 与评测清单不一致，请使用独立的 Compose 项目初始化。"
            )

        llm = create_llm_client(cfg)
        audit = AuditStore(Path(scratch) / "audit.sqlite3")
        tools = ReadonlyToolService(repo, audit_store=audit, reference_time=REFERENCE_NOW)
        mt = eval_multiturn_20(
            settings=cfg, tools=tools, llm_client=llm, audit_store=audit, sessions_data=sessions
        )
        sop = eval_sop_retrieval_50(repo=repo, queries_data=queries, top_k=cfg.sop_top_k)
        reg = eval_tool_selection_80(settings=cfg, llm_client=llm, cases_data=routes)
        adv = eval_adversarial_20(
            settings=cfg,
            repo=repo,
            llm_client=llm,
            audit_store=audit,
            cases_data=boundaries,
            reference_time=REFERENCE_NOW,
        )

    v2_accuracy = float(reg["iterations"]["v2_final"]["accuracy_pct"])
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
            "token_estimate_mode": (
                "character_fallback_used" if is_token_estimate_fallback() else "cl100k_base"
            ),
        },
        "multiturn_state_and_tokens": mt,
        "sop_retrieval_50": sop,
        "tool_selection_regression_80": reg,
        "adversarial_security_20": adv,
        "core_checks_passed": (
            mt["both_retained_count"] == len(sessions)
            and adv["overall_pass_count"] == len(boundaries)
            and sop["hybrid_hits"] >= sop["vector_only_hits"]
            and sop["hybrid_hit_rate_pct"] >= MIN_HYBRID_HIT_RATE_PCT
            and v2_accuracy >= MIN_V2_TOOL_ACCURACY_PCT
        ),
    }
    _atomic_write_text(
        output / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2)
    )
    _atomic_write_text(output / "eval_report.md", render_markdown_report(metrics))
    print(output.resolve())
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="新报告目录，默认按 UTC 时间创建")
    args = parser.parse_args()
    results = run_all_evaluations(args.output_dir)
    print(render_markdown_report(results))
    sys.exit(0 if results["core_checks_passed"] else 1)
