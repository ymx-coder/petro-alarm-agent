"""合成石化园区防爆巡检告警台账、检修规程与全量评测数据集。

运行方式：
    python scripts/generate_data.py
    python scripts/generate_data.py --load-postgres
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT / "scripts", SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fixtures.cases import (  # noqa: E402
    build_adversarial_20,
    build_multiturn_20,
    build_sop_eval_50,
    build_tool_regression_80,
)
from fixtures.manifest import canonical_json_sha256, strict_json_loads, validate_source_manifest  # noqa: E402
from fixtures.plant import REFERENCE_NOW as REFERENCE_NOW  # noqa: E402
from fixtures.plant import build_alarms, build_devices, build_sops  # noqa: E402
from petro_alarm_agent.adapters.embeddings import create_embedding_client  # noqa: E402
from petro_alarm_agent.config import get_settings  # noqa: E402
from petro_alarm_agent.storage import OfflineSQLiteRepository, PostgresRepository  # noqa: E402


def _write_json_no_overwrite(path: Path, data: object) -> None:
    """Publish complete JSON without overwriting an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            # If wrapping fails, ownership of the raw descriptor may remain
            # here. Close it before the surrounding cleanup unlinks the file.
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp_path, path)
        except FileExistsError:
            if not _json_file_matches(path, data):
                raise FileExistsError(
                    f"{path.name} 已被修改或被并发进程以不同内容创建，请指定新的 --output-dir"
                ) from None
        except BaseException:
            # A signal can arrive after link() completes but before Python
            # returns to the caller. Remove only the link to our staged file.
            try:
                if os.path.samefile(tmp_path, path):
                    path.unlink()
            except FileNotFoundError:
                pass
            raise
    finally:
        tmp_path.unlink(missing_ok=True)


def _json_file_matches(path: Path, data: object) -> bool:
    try:
        existing = strict_json_loads(path.read_text(encoding="utf-8"))
        return canonical_json_sha256(existing) == canonical_json_sha256(data)
    except ValueError:
        # Invalid JSON or undecodable text is a conflict, not an empty fixture.
        return False


def _publish_fixture_batch(output: Path, fixtures: dict[str, object]) -> None:
    """Stage all serialized inputs before linking; rollback only our own links."""
    with tempfile.TemporaryDirectory(dir=output, prefix=".fixtures-") as scratch:
        staging = Path(scratch)
        for name, rows in fixtures.items():
            _write_json_no_overwrite(staging / f"{name}.json", rows)
        try:
            for name, rows in fixtures.items():
                source, dest = staging / f"{name}.json", output / f"{name}.json"
                try:
                    os.link(source, dest)
                except FileExistsError:
                    if not _json_file_matches(dest, rows):
                        raise FileExistsError(f"{dest.name} 已被修改，请指定新的 --output-dir") from None
        except BaseException:
            # Include a link that completed immediately before interruption.
            for name in reversed(fixtures):
                source, dest = staging / f"{name}.json", output / f"{name}.json"
                try:
                    if os.path.samefile(source, dest):
                        dest.unlink()
                except FileNotFoundError:
                    pass
            raise


# 兼容旧名：语义已改为不覆盖独占写，不再是 replace 式原子覆盖。
_atomic_write_json = _write_json_no_overwrite


def generate_all(output_dir: Path, *, load_postgres: bool = False) -> dict[str, int]:
    """显式准备演示数据。回放和服务启动不应重置数据库或用户维护的样例。"""
    settings = get_settings()
    if load_postgres and not settings.database_url.strip():
        raise ValueError("--load-postgres 需要为演示库设置 DATABASE_URL")
    if load_postgres and settings.app_env == "production":
        raise ValueError("禁止在生产环境导入合成数据")

    output_dir.mkdir(parents=True, exist_ok=True)
    source_manifest_path = output_dir / "public_sops_sources.json"
    public_sops_path = output_dir / "sops.json"
    if source_manifest_path.is_file() and not public_sops_path.is_file():
        raise ValueError("来源清单存在但缺少对应语料文件，请先恢复语料。")
    devices, alarms = build_devices(), build_alarms()
    if source_manifest_path.is_file():
        from petro_alarm_agent.schemas import SOPDocument

        raw_sops = strict_json_loads(public_sops_path.read_text(encoding="utf-8"))
        source_manifest = strict_json_loads(source_manifest_path.read_text(encoding="utf-8"))
        validate_source_manifest(source_manifest, raw_sops)
        sops = [SOPDocument.model_validate(item) for item in raw_sops]
    else:
        sops = build_sops()
    fixtures = {
        "devices": [d.model_dump(mode="json") for d in devices],
        "alarms": [a.model_dump(mode="json") for a in alarms],
        "sops": [s.model_dump(mode="json") for s in sops],
        "sop_eval_50": build_sop_eval_50(),
        "multiturn_20": build_multiturn_20(),
        "tool_selection_regression_80": build_tool_regression_80(),
        "adversarial_20": build_adversarial_20(),
    }
    # 先检查整批已有清单，避免生成到一半才发现有人工调整过的问询。
    for name, rows in fixtures.items():
        path = output_dir / f"{name}.json"
        if path.exists() and not _json_file_matches(path, rows):
            raise FileExistsError(f"{path.name} 已被修改，请指定新的 --output-dir")
    _publish_fixture_batch(output_dir, fixtures)

    embedding = create_embedding_client(settings)
    if load_postgres:
        repo = PostgresRepository(settings.database_url, embedding)
    else:
        repo = OfflineSQLiteRepository(output_dir / "petro_alarm.sqlite3", embedding)
    try:
        repo.seed_data(devices=devices, alarms=alarms, sops=sops)
    finally:
        repo.close()
    return {name: len(rows) for name, rows in fixtures.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="生成石化园区告警排查 Agent 合成数据与评测集")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--load-postgres", action="store_true")
    args = parser.parse_args()
    summary = generate_all(args.output_dir, load_postgres=args.load_postgres)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
