"""集中式配置管理（基于 Pydantic Settings）。"""

from __future__ import annotations

import logging
import secrets
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("petro_alarm_agent.config")


class Settings(BaseSettings):
    """应用运行配置，敏感字段仅从环境变量读取，禁止硬编码生产密钥。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "production"] = Field(default="development")

    llm_mode: Literal["auto", "openai", "mock"] = Field(default="auto")
    llm_base_url: str = Field(default="")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="deepseek-chat")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)

    embedding_mode: Literal["auto", "local_bge", "openai", "offline"] = Field(default="auto")
    embedding_base_url: str = Field(default="")
    embedding_api_key: str = Field(default="")
    embedding_model: str = Field(default="BAAI/bge-small-zh-v1.5")
    embedding_model_path: str = Field(default="")
    embedding_dim: int = Field(default=512, ge=32, le=4096)

    # 生产环境强制通过环境变量注入 >=32 字符 AUTH_SECRET_KEY；开发环境未设置时自动落盘复用本地临时密钥
    auth_secret_key: str = Field(default="")
    auth_token_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    demo_operator_passcode: str = Field(default="")

    storage_backend: Literal["auto", "postgres", "offline"] = Field(default="auto")
    database_url: str = Field(default="")
    offline_db_path: Path = Field(default=PROJECT_ROOT / "data" / "petro_alarm.sqlite3")
    session_db_path: Path | None = Field(default=None)
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    prompts_dir: Path = Field(default=PROJECT_ROOT / "prompts")

    # 只有开发回放使用固定时钟。实时服务按服务器 UTC 时钟截取告警窗口。
    replay_reference_time: AwareDatetime | None = None
    session_ttl_seconds: int = Field(default=1800, ge=1, le=86400)
    max_sessions: int = Field(default=1000, ge=1, le=100000)

    prompt_version: str = Field(default="v2_final")
    max_recent_messages: int = Field(default=2, ge=1, le=10)
    sop_top_k: int = Field(default=5, ge=1, le=20)

    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8080, ge=1, le=65535)

    @model_validator(mode="after")
    def validate_clock(self) -> Settings:
        if self.app_env == "production" and self.replay_reference_time is not None:
            raise ValueError("生产环境不能设置 REPLAY_REFERENCE_TIME。")
        return self

    def resolve_auth_secret_key(self) -> str:
        """获取或生成持久化本地开发密钥；生产环境缺失密钥时立即拒绝启动。"""
        if self.auth_secret_key.strip():
            if len(self.auth_secret_key.strip()) < 32:
                raise ValueError("AUTH_SECRET_KEY 长度不得少于 32 个字符。")
            return self.auth_secret_key.strip()
        if self.app_env == "production":
            raise ValueError("APP_ENV=production 模式下必须显式配置环境变量 AUTH_SECRET_KEY。")
        dev_key_file = self.data_dir / ".dev_jwt_secret"
        dev_key_file.parent.mkdir(parents=True, exist_ok=True)
        if dev_key_file.exists():
            cached = dev_key_file.read_text(encoding="utf-8").strip()
            if len(cached) >= 32:
                return cached
        generated = secrets.token_hex(32)
        dev_key_file.write_text(generated, encoding="utf-8")
        logger.warning(
            "开发环境未配置 AUTH_SECRET_KEY，已在 %s 生成本地复用开发密钥（生产部署请务必通过环境变量注入）。",
            dev_key_file,
        )
        return generated


def get_settings() -> Settings:
    """获取当前配置实例。"""
    return Settings()
