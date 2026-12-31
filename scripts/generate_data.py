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
from fixtures.plant import REFERENCE_NOW as REFERENCE_NOW  # noqa: E402
from fixtures.plant import build_alarms, build_devices, build_sops  # noqa: E402
from petro_alarm_agent.adapters.embeddings import create_embedding_client  # noqa: E402
from petro_alarm_agent.config import get_settings  # noqa: E402
from petro_alarm_agent.storage import OfflineSQLiteRepository, PostgresRepository  # noqa: E402


def _write_json_no_overwrite(path: Path, data: object) -> None:
    """O_EXCL 独占创建写入（73）：检查与写入之间不存在覆盖竞态窗口。

    文件已存在时只接受内容完全相同（幂等重跑/并发同内容胜者），内容不同
    直接报错，绝不 os.replace 覆盖人工修改或并发进程刚写好的文件。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        existing = path.read_text(encoding="utf-8")
        try:
            same = json.loads(existing) == data
        except json.JSONDecodeError:
            same = False
        if not same:
            raise FileExistsError(
                f"{path.name} 已被修改或被并发进程以不同内容创建，请指定新的 --output-dir"
            ) from None
        return
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # 独占创建后写失败：清掉自己刚建的残缺文件，避免毒化后续重跑。
        path.unlink(missing_ok=True)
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
    devices, alarms = build_devices(), build_alarms()
    public_sops_path = output_dir / "sops.json"
    if (output_dir / "public_sops_sources.json").is_file() and public_sops_path.is_file():
        from petro_alarm_agent.schemas import SOPDocument

        sops = [
            SOPDocument.model_validate(item)
            for item in json.loads(public_sops_path.read_text(encoding="utf-8"))
        ]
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
        # 不再先 exists 检查再写（竞态窗口）：O_EXCL 独占创建，存在则比内容（73）。
        _write_json_no_overwrite(output_dir / f"{name}.json", rows)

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
