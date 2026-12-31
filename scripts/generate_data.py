"""合成石化园区防爆巡检告警台账、检修规程与全量评测数据集。

运行方式：
    python scripts/generate_data.py
    python scripts/generate_data.py --load-postgres
"""

from __future__ import annotations

import argparse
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
from fixtures.manifest import canonical_json_sha256  # noqa: E402
from fixtures.plant import REFERENCE_NOW as REFERENCE_NOW  # noqa: E402
from fixtures.plant import build_alarms, build_devices, build_sops  # noqa: E402
from petro_alarm_agent.adapters.embeddings import create_embedding_client  # noqa: E402
from petro_alarm_agent.config import get_settings  # noqa: E402
from petro_alarm_agent.storage import OfflineSQLiteRepository, PostgresRepository  # noqa: E402


def _atomic_write_json(path: Path, data: object) -> None:
    """先写完整临时文件，然后以原子、不覆盖的方式发布新 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # 不覆盖检查与发布之间另一进程新创建的用户文件。
            os.link(tmp_path, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != data:
                raise
    finally:
        tmp_path.unlink(missing_ok=True)


def generate_all(output_dir: Path, *, load_postgres: bool = False) -> dict[str, int]:
    """显式准备演示数据。回放和服务启动不应重置数据库或用户维护的样例。"""
    settings = get_settings()
    if load_postgres and not settings.database_url.strip():
        raise ValueError("--load-postgres 需要为演示库设置 DATABASE_URL")
    if load_postgres and settings.app_env == "production":
        raise ValueError("禁止在生产环境导入合成数据")

    output_dir.mkdir(parents=True, exist_ok=True)
    devices, alarms = build_devices(), build_alarms()
    public_sops_path = output_dir / "sops.json"
    sources_path = output_dir / "public_sops_sources.json"
    if sources_path.is_file():
        from petro_alarm_agent.schemas import SOPDocument

        if not public_sops_path.is_file():
            raise FileNotFoundError("公开语料来源清单存在，但 sops.json 不存在。")
        source_manifest = json.loads(sources_path.read_text(encoding="utf-8"))
        raw_sops = json.loads(public_sops_path.read_text(encoding="utf-8"))
        expected_hash = source_manifest.get("sops_sha256")
        # 新生成的来源清单包含语料内容哈希；历史无哈希清单仍支持读取。
        if expected_hash and expected_hash != canonical_json_sha256(raw_sops):
            raise ValueError("公开规程与来源清单不匹配，请核对同一批完整文件。")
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
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != rows:
            raise FileExistsError(f"{path.name} 已被修改，请指定新的 --output-dir")
    for name, rows in fixtures.items():
        path = output_dir / f"{name}.json"
        if not path.exists():
            _atomic_write_json(path, rows)

    embedding = create_embedding_client(settings)
    if load_postgres:
        repo = PostgresRepository(settings.database_url, embedding)
    else:
        repo = OfflineSQLiteRepository(output_dir / "petro_alarm.sqlite3", embedding)
    repo.seed_data(devices=devices, alarms=alarms, sops=sops)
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
