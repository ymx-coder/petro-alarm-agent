"""Pytest 共享夹具：初始化离线合成数据与 SQLite 仓库。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_data import REFERENCE_NOW, build_alarms, build_devices, build_sops  # noqa: E402
from petro_alarm_agent.adapters.embeddings import OfflineLSAEmbeddingClient  # noqa: E402
from petro_alarm_agent.storage import OfflineSQLiteRepository  # noqa: E402


@pytest.fixture()
def seeded_repo(tmp_path: Path) -> OfflineSQLiteRepository:
    """提供独立隔离的已灌库离线仓库。"""
    embedding = OfflineLSAEmbeddingClient(dimension=128)
    repo = OfflineSQLiteRepository(tmp_path / "test_petro.sqlite3", embedding)
    repo.seed_data(devices=build_devices(), alarms=build_alarms(), sops=build_sops())
    return repo


@pytest.fixture()
def reference_now():
    return REFERENCE_NOW
