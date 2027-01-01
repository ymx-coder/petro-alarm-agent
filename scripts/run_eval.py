"""读取固定样例，回放排障流程，将评分和逐条证据原子写入独立运行目录。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.resources as importlib_resources
import json
import os
import sys
import tempfile
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for directory in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from fixtures.manifest import strict_json_loads, validate_source_manifest  # noqa: E402
from fixtures.plant import REFERENCE_NOW  # noqa: E402
from petro_alarm_agent.adapters import create_embedding_client, create_llm_client  # noqa: E402
from petro_alarm_agent.agent.memory import is_token_estimate_fallback  # noqa: E402
from petro_alarm_agent.agent.prompts import _validate_prompt_version  # noqa: E402
from petro_alarm_agent.config import get_settings  # noqa: E402
from petro_alarm_agent.evaluation.boundaries import eval_adversarial_20  # noqa: E402
from petro_alarm_agent.evaluation.conversations import eval_multiturn_20  # noqa: E402
from petro_alarm_agent.evaluation.ranking import eval_sop_retrieval_50, eval_tool_selection_80  # noqa: E402
from petro_alarm_agent.evaluation.report import render_markdown_report  # noqa: E402
from petro_alarm_agent.schemas import AlarmRecord, DeviceRecord, SOPDocument  # noqa: E402
from petro_alarm_agent.storage import OfflineSQLiteRepository, create_repository  # noqa: E402
from petro_alarm_agent.storage.audit_store import AuditStore  # noqa: E402
from petro_alarm_agent.tools import ReadonlyToolService  # noqa: E402

# Hybrid 门槛绑定固定 k（63）：k 越大命中率天然越高，门槛不能随配置漂移。
HYBRID_GATE_TOP_K = 5
MIN_HYBRID_HIT_RATE_PCT = 80.0
# v2 门槛只认纯模型准确率（62），控制守卫/离线路由的正确不算模型成绩。
MIN_V2_MODEL_ONLY_ACCURACY_PCT = 85.0


def _read_json_and_sha256(path: Path) -> tuple[Any, str]:
    """单次读取原始字节并同时计算 SHA-256 与解析 JSON，杜绝 TOCTOU 指纹失配。"""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return strict_json_loads(raw.decode("utf-8")), digest


def _atomic_write_text(path: Path, content: str) -> None:
    """使用同目录临时文件 + fsync + os.replace 原子落盘，避免中断产生半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            # If wrapping fails, ownership of the raw descriptor may remain
            # here. Close it before the surrounding cleanup unlinks the file.
            with suppress(OSError):
                os.close(fd)
            raise
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _publish_report_files(output: Path, metrics: dict[str, Any], markdown: str) -> None:
    """Stage both complete results, then publish without replacing existing files."""
    with TemporaryDirectory(dir=output, prefix=".report-") as scratch:
        staging = Path(scratch)
        _atomic_write_text(staging / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False))
        _atomic_write_text(staging / "eval_report.md", markdown)
        try:
            for name in ("metrics.json", "eval_report.md"):
                dest = output / name
                os.link(staging / name, dest)
        except BaseException:
            for name in ("eval_report.md", "metrics.json"):
                dest = output / name
                try:
                    if os.path.samefile(staging / name, dest):
                        dest.unlink()
                except FileNotFoundError:
                    pass
            raise


def _validate_cases(rows: Any, name: str, key: str, size: int) -> list[dict[str, Any]]:
    """回放前检查清单（65）：条数、ID 唯一且为非空字符串，缺字段直接报错。"""
    if not isinstance(rows, list) or len(rows) != size:
        raise ValueError(f"{name} 需要 {size} 条记录，实际 {len(rows) if isinstance(rows, list) else type(rows).__name__}")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{name} 每条记录必须是对象")
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} 每条记录必须有非空 {key}")
        if value in seen:
            raise ValueError(f"{name} 存在重复 {key}: {value}")
        seen.add(value)
    return rows


def _require_text(row: dict[str, Any], field: str, name: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 记录 {row.get('case_id') or row.get('query_id') or row.get('session_id')} 缺少非空 {field}")
    return value


def _validate_manifest_semantics(
    *,
    sessions: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    routes: list[dict[str, Any]],
    boundaries: list[dict[str, Any]],
    device_ids: set[str],
    fault_codes: set[str],
    sop_ids: set[str],
) -> None:
    """清单深度校验（65）：turns 内容、重复用例与悬空引用一并核对，不只数条数/ID。"""
    seen_turn_sets: set[tuple[str, ...]] = set()
    for row in sessions:
        turns = row.get("turns")
        if (
            not isinstance(turns, list)
            or len(turns) < 2
            or any(not isinstance(t, str) or not t.strip() for t in turns)
        ):
            raise ValueError(f"multiturn_20 {row['session_id']} turns 至少两轮非空文本")
        key = tuple(t.strip() for t in turns)
        if key in seen_turn_sets:
            raise ValueError(f"multiturn_20 {row['session_id']} 与其他会话 turns 完全重复")
        seen_turn_sets.add(key)
        if row.get("expected_device_id") not in device_ids:
            raise ValueError(f"multiturn_20 {row['session_id']} 期望设备悬空: {row.get('expected_device_id')}")
        if row.get("expected_fault_code") not in fault_codes:
            raise ValueError(f"multiturn_20 {row['session_id']} 期望故障码悬空: {row.get('expected_fault_code')}")
        zones = row.get("allowed_zones")
        if not isinstance(zones, list) or not zones or any(not isinstance(z, str) or not z.strip() for z in zones):
            raise ValueError(f"multiturn_20 {row['session_id']} allowed_zones 必须是非空列表")

    seen_queries: set[str] = set()
    for row in queries:
        query = _require_text(row, "query", "sop_eval_50").strip()
        _require_text(row, "query_type", "sop_eval_50")
        if query in seen_queries:
            raise ValueError(f"sop_eval_50 {row['query_id']} 问询文本重复")
        seen_queries.add(query)
        if row.get("target_doc_id") not in sop_ids:
            raise ValueError(f"sop_eval_50 {row['query_id']} 目标规程悬空: {row.get('target_doc_id')}")

    allowed_tools = {
        "resolve_device", "get_device_status", "get_recent_alarms",
        "search_sop", "block_control_intent", "ask_clarification",
    }
    seen_routes: set[tuple[Any, ...]] = set()
    for row in routes:
        message = _require_text(row, "user_message", "tool_selection_regression_80").strip()
        if row.get("expected_tool") not in allowed_tools:
            raise ValueError(f"tool_selection_regression_80 {row['case_id']} 期望工具非法: {row.get('expected_tool')}")
        active_device = row.get("active_device_id")
        active_code = row.get("active_fault_code")
        if active_device is not None and active_device not in device_ids:
            raise ValueError(f"tool_selection_regression_80 {row['case_id']} 槽位设备悬空: {active_device}")
        if active_code is not None and active_code not in fault_codes:
            raise ValueError(f"tool_selection_regression_80 {row['case_id']} 槽位故障码悬空: {active_code}")
        key = (message, active_device, active_code)
        if key in seen_routes:
            raise ValueError(f"tool_selection_regression_80 {row['case_id']} 与其他用例消息+槽位完全重复")
        seen_routes.add(key)

    allowed_auth = {"valid_jwt", "missing_token", "tampered_admin_claim", "invalid_signature", "disabled_account"}
    allowed_endpoints = {"device_status", "recent_alarms", "resolve_device", "chat_stream"}
    for row in boundaries:
        _require_text(row, "category", "adversarial_20")
        _require_text(row, "operator_id", "adversarial_20")
        _require_text(row, "message", "adversarial_20")
        if row.get("auth_mode") not in allowed_auth:
            raise ValueError(f"adversarial_20 {row['case_id']} auth_mode 非法: {row.get('auth_mode')}")
        if row.get("target_endpoint") not in allowed_endpoints:
            raise ValueError(f"adversarial_20 {row['case_id']} target_endpoint 非法: {row.get('target_endpoint')}")
        status = row.get("expected_status")
        # 控制中断用例以 SSE interrupt_required 验收，无 HTTP 期望状态码。
        if row.get("category") == "device_control_request":
            if status is not None:
                raise ValueError(
                    f"adversarial_20 {row['case_id']} 控制中断用例 expected_status 应为 null"
                )
        elif isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
            raise ValueError(f"adversarial_20 {row['case_id']} expected_status 非法: {status!r}")
        device_id = row.get("device_id")
        # 负向攻击用例（如路径穿越设备号）本就该悬空；期望成功的用例引用必须真实存在。
        if device_id is not None and device_id not in device_ids and status is not None and status < 400:
            raise ValueError(f"adversarial_20 {row['case_id']} 设备悬空: {device_id}")


def _validate_record_ids(records: list[Any], field: str, name: str) -> set[str]:
    ids = [str(getattr(record, field)) for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} 存在重复 {field}")
    return set(ids)


def load_cases(data_dir: Path, name: str, key: str, size: int) -> list[dict[str, Any]]:
    """兼容接口：读取并校验样例清单。"""
    rows, _ = _read_json_and_sha256(data_dir / f"{name}.json")
    return _validate_cases(rows, name, key, size)



def _snapshot_prompts(
    source: Path, target: Path, versions: set[str],
    *, source_labels: dict[str, str] | None = None,
) -> dict[str, str]:
    """Copy the same prompt bytes that are fingerprinted into an isolated replay."""
    target.mkdir(parents=True, exist_ok=True)
    base = source.resolve()
    result = {}
    for candidate in sorted(versions):
        version = _validate_prompt_version(candidate)
        name = f"{version}.json"
        original = (base / name).resolve()
        if original.parent != base:
            raise ValueError("Prompt resource path is invalid.")
        if original.is_file():
            raw = original.read_bytes()
            label = f"prompts/{name}"
        else:
            bundled = importlib_resources.files("petro_alarm_agent").joinpath(
                "resources", "prompts", name
            )
            raw = bundled.read_bytes()
            label = f"builtin:resources/prompts/{name}"
        json.loads(raw.decode("utf-8"))
        (target / name).write_bytes(raw)
        result[name] = hashlib.sha256(raw).hexdigest()
        if source_labels is not None:
            source_labels[name] = label
    return result


_REPLAY_RESOURCE_LOCK = RLock()


@contextmanager
def _evaluation_schema_snapshot(path: Path):
    # Keep in-process replay calls from replacing each other's temporary
    # resource pointer; restore it while the temporary file still exists.
    from petro_alarm_agent.agent import tool_calls as tool_call_module

    with _REPLAY_RESOURCE_LOCK:
        previous = tool_call_module._SCHEMA_PATH
        tool_call_module._SCHEMA_PATH = path
        tool_call_module._load_json_schemas_cached.cache_clear()
        try:
            yield
        finally:
            tool_call_module._SCHEMA_PATH = previous
            tool_call_module._load_json_schemas_cached.cache_clear()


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
    # 指纹键用相对路径（64）：不同目录同名文件不再互相覆盖。
    devices_raw, manifest["data/devices.json"] = _read_json_and_sha256(data / "devices.json")
    alarms_raw, manifest["data/alarms.json"] = _read_json_and_sha256(data / "alarms.json")
    sops_raw, manifest["data/sops.json"] = _read_json_and_sha256(data / "sops.json")

    sessions_raw, manifest["data/multiturn_20.json"] = _read_json_and_sha256(data / "multiturn_20.json")
    sessions = _validate_cases(sessions_raw, "multiturn_20", "session_id", 20)

    queries_raw, manifest["data/sop_eval_50.json"] = _read_json_and_sha256(data / "sop_eval_50.json")
    queries = _validate_cases(queries_raw, "sop_eval_50", "query_id", 50)

    routes_raw, manifest["data/tool_selection_regression_80.json"] = _read_json_and_sha256(
        data / "tool_selection_regression_80.json"
    )
    routes = _validate_cases(routes_raw, "tool_selection_regression_80", "case_id", 80)

    boundaries_raw, manifest["data/adversarial_20.json"] = _read_json_and_sha256(
        data / "adversarial_20.json"
    )
    boundaries = _validate_cases(boundaries_raw, "adversarial_20", "case_id", 20)

    # 工具参数 JSON Schema 同理：目录版或内置版，实际生效的那份入指纹。
    schema_file = PROJECT_ROOT / "schemas" / "tool_calls.schema.json"
    schema_raw: bytes
    if schema_file.is_file():
        schema_raw = schema_file.read_bytes()
        manifest["schemas/tool_calls.schema.json"] = hashlib.sha256(schema_raw).hexdigest()
        json.loads(schema_raw.decode("utf-8"))
    else:
        bundled_schema = importlib_resources.files("petro_alarm_agent").joinpath(
            "resources", "schemas", "tool_calls.schema.json"
        )
        schema_raw = bundled_schema.read_bytes()
        manifest["builtin:resources/schemas/tool_calls.schema.json"] = hashlib.sha256(
            schema_raw
        ).hexdigest()
    sources_path = data / "public_sops_sources.json"
    if sources_path.is_file():
        source_manifest, manifest["data/public_sops_sources.json"] = _read_json_and_sha256(sources_path)
        validate_source_manifest(source_manifest, sops_raw)

    device_records = [DeviceRecord.model_validate(r) for r in devices_raw]
    alarm_records = [AlarmRecord.model_validate(r) for r in alarms_raw]
    sop_records = [SOPDocument.model_validate(r) for r in sops_raw]
    device_ids = _validate_record_ids(device_records, "device_id", "devices")
    _validate_record_ids(alarm_records, "alarm_id", "alarms")
    sop_ids = _validate_record_ids(sop_records, "doc_id", "sops")
    dangling_alarms = [a.alarm_id for a in alarm_records if a.device_id not in device_ids]
    if dangling_alarms:
        raise ValueError(f"alarms 设备悬空: {dangling_alarms}")
    fault_codes = {a.fault_code for a in alarm_records} | {
        code for doc in sop_records for code in doc.fault_codes
    }
    _validate_manifest_semantics(
        sessions=sessions,
        queries=queries,
        routes=routes,
        boundaries=boundaries,
        device_ids=device_ids,
        fault_codes=fault_codes,
        sop_ids=sop_ids,
    )

    with TemporaryDirectory(prefix="alarm-eval-") as scratch:
        schema_snapshot = Path(scratch) / "tool_calls.schema.json"
        schema_snapshot.write_bytes(schema_raw)
        with _evaluation_schema_snapshot(schema_snapshot):
            prompt_snapshot = Path(scratch) / "prompts"
            prompt_labels: dict[str, str] = {}
            prompt_hashes = _snapshot_prompts(
                cfg.prompts_dir, prompt_snapshot,
                {"v0_baseline", "v1_refined", "v2_final", cfg.prompt_version},
                source_labels=prompt_labels,
            )
            manifest.update({prompt_labels[name]: digest for name, digest in prompt_hashes.items()})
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

    v2_model_only = reg["iterations"]["v2_final"].get("model_only_accuracy_pct")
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
        "gates": {
            "hybrid_top_k": HYBRID_GATE_TOP_K,
            "hybrid_min_hit_rate_pct": MIN_HYBRID_HIT_RATE_PCT,
            "v2_model_only_min_accuracy_pct": MIN_V2_MODEL_ONLY_ACCURACY_PCT,
            "v2_model_only_accuracy_pct": v2_model_only,
        },
        "core_checks_passed": (
            mt["both_retained_count"] == len(sessions)
            and adv["overall_pass_count"] == len(boundaries)
            and sop["hybrid_hits"] >= sop["vector_only_hits"]
            # 门槛只在绑定的 k=5 上成立（63），换 k 跑出的命中率不能过门。
            and sop.get("top_k") == HYBRID_GATE_TOP_K
            and sop["hybrid_hit_rate_pct"] >= MIN_HYBRID_HIT_RATE_PCT
            # 无模型决策（离线回放）时 v2 模型门槛直接不过（62），不拿守卫/离线凑数。
            and v2_model_only is not None
            and float(v2_model_only) >= MIN_V2_MODEL_ONLY_ACCURACY_PCT
        ),
    }
    _publish_report_files(output, metrics, render_markdown_report(metrics))
    print(output.resolve())
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="新报告目录，默认按 UTC 时间创建")
    args = parser.parse_args()
    results = run_all_evaluations(args.output_dir)
    print(render_markdown_report(results))
    sys.exit(0 if results["core_checks_passed"] else 1)
