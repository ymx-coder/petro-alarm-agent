"""Pytest 共享夹具：隔离开发者 .env/数据目录，初始化离线合成数据与 SQLite 仓库。"""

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


# Settings 全部字段对应的环境变量名；测试不得读开发者 .env 或写真实 data/（95）
_SETTINGS_ENV_VARS = (
    "APP_ENV", "LLM_MODE", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS", "LLM_ENABLE_THINKING", "LLM_MAX_TOKENS",
    "LLM_TEMPERATURE", "LLM_TOP_P", "EMBEDDING_MODE", "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY", "EMBEDDING_MODEL", "EMBEDDING_MODEL_PATH",
    "EMBEDDING_DIM", "AUTH_SECRET_KEY", "AUTH_TOKEN_TTL_SECONDS",
    "DEMO_OPERATOR_PASSCODE", "ADMIN_DEMO_PASSCODE", "OPERATOR_PASSCODES_JSON",
    "AUTH_RATE_LIMIT_WINDOW_SECONDS", "AUTH_RATE_LIMIT_MAX_ATTEMPTS",
    "AUTH_LOCKOUT_THRESHOLD", "AUTH_LOCKOUT_SECONDS",
    "CHAT_RATE_LIMIT_PER_MINUTE", "CHAT_MAX_CONCURRENCY", "STORAGE_BACKEND",
    "DATABASE_URL", "OFFLINE_DB_PATH", "SESSION_DB_PATH", "DATA_DIR",
    "PROMPTS_DIR", "REPLAY_REFERENCE_TIME", "SESSION_TTL_SECONDS",
    "MAX_SESSIONS", "MAX_SESSIONS_PER_OPERATOR", "PROMPT_VERSION",
    "MAX_RECENT_MESSAGES", "SOP_TOP_K", "LOG_LEVEL", "API_HOST", "API_PORT",
    "POSTGRES_PASSWORD", "READER_PASSWORD",
)


@pytest.fixture(autouse=True)
def _isolate_developer_env(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
):
    """每测在无 .env 的临时目录运行，数据路径指向 tmp，杜绝污染真实 data/。

    用独立 mktemp 目录而非测试自己的 tmp_path，避免污染断言 tmp 为空的用例。
    """
    for name in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    work_dir = tmp_path_factory.mktemp("isolated-env")
    data_dir = work_dir / "isolated-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("OFFLINE_DB_PATH", str(data_dir / "petro_alarm.sqlite3"))
    monkeypatch.setenv("SESSION_DB_PATH", str(data_dir / "sessions.sqlite3"))
    monkeypatch.setenv("PROMPTS_DIR", str(PROJECT_ROOT / "prompts"))
    # Settings 的 env_file=".env" 相对 cwd 解析；切到 tmp 后读不到开发者 .env
    monkeypatch.chdir(work_dir)
    yield
