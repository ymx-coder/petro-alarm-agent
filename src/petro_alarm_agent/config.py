"""集中式配置管理（基于 Pydantic Settings）。"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import secrets
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_data_dir() -> Path:
    # 源码运行保留项目 data/；安装到 site-packages 的 wheel 使用可写用户目录。
    if (PROJECT_ROOT / "src" / "petro_alarm_agent").is_dir():
        return PROJECT_ROOT / "data"
    return Path.home() / ".petro-alarm-agent"


logger = logging.getLogger("petro_alarm_agent.config")

MIN_SECRET_LENGTH = 32
MIN_SECRET_UNIQUE_CHARS = 8


def validate_secret_key_strength(secret_key: str) -> str:
    """校验签名密钥长度与最小字符熵，拒绝重复单字符等弱密钥。"""
    cleaned = secret_key.strip()
    if len(cleaned) < MIN_SECRET_LENGTH:
        raise ValueError(f"AUTH_SECRET_KEY 长度不得少于 {MIN_SECRET_LENGTH} 个字符。")
    if len(set(cleaned)) < MIN_SECRET_UNIQUE_CHARS:
        raise ValueError(
            f"AUTH_SECRET_KEY 熵值不足，去重字符数不得少于 {MIN_SECRET_UNIQUE_CHARS} 个。"
        )
    return cleaned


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
    llm_model: str = Field(default="Qwen3-14B")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    llm_enable_thinking: bool = Field(default=False)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_top_p: float = Field(default=0.8, gt=0.0, le=1.0)

    embedding_mode: Literal["auto", "local_bge", "openai", "offline"] = Field(default="auto")
    embedding_base_url: str = Field(default="")
    embedding_api_key: str = Field(default="")
    embedding_model: str = Field(default="BAAI/bge-small-zh-v1.5")
    embedding_model_path: str = Field(default="")
    embedding_dim: int = Field(default=512, ge=32, le=4096)

    # 生产环境强制通过环境变量注入高熵 AUTH_SECRET_KEY；开发环境未设置时原子落盘复用本地临时密钥
    auth_secret_key: str = Field(default="")
    auth_token_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    demo_operator_passcode: str = Field(default="")
    # 管理员演示口令与普通操作员隔离，防止共享口令直接提权至 plant_admin
    admin_demo_passcode: str = Field(default="")
    # 支持通过 JSON 映射为不同账号配置独立口令：{"op_zone_a": "...", "admin_chief": "..."}
    operator_passcodes_json: str = Field(default="")

    # 认证与聊天接口内存滑动窗口限流及并发控制（设为 0 可在特定压测中显式关闭限流）
    auth_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    auth_rate_limit_max_attempts: int = Field(default=30, ge=0, le=10000)
    auth_lockout_threshold: int = Field(default=5, ge=0, le=1000)
    auth_lockout_seconds: int = Field(default=60, ge=1, le=3600)
    chat_rate_limit_per_minute: int = Field(default=60, ge=0, le=10000)
    chat_max_concurrency: int = Field(default=16, ge=1, le=512)

    storage_backend: Literal["auto", "postgres", "offline"] = Field(default="auto")
    database_url: str = Field(default="")
    offline_db_path: Path = Field(default_factory=lambda: _default_data_dir() / "petro_alarm.sqlite3")
    session_db_path: Path | None = Field(default=None)
    data_dir: Path = Field(default_factory=_default_data_dir)
    prompts_dir: Path = Field(default=PROJECT_ROOT / "prompts")

    # 只有开发回放使用固定时钟。实时服务按服务器 UTC 时钟截取告警窗口。
    replay_reference_time: AwareDatetime | None = None
    session_ttl_seconds: int = Field(default=1800, ge=1, le=86400)
    max_sessions: int = Field(default=1000, ge=1, le=100000)
    max_sessions_per_operator: int = Field(default=100, ge=1, le=10000)

    prompt_version: str = Field(default="v2_final")
    max_recent_messages: int = Field(default=2, ge=1, le=10)
    sop_top_k: int = Field(default=5, ge=1, le=20)

    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8080, ge=1, le=65535)

    @model_validator(mode="after")
    def validate_clock(self) -> Settings:
        if "offline_db_path" not in self.model_fields_set:
            self.offline_db_path = self.data_dir / "petro_alarm.sqlite3"
        if self.app_env == "production" and self.replay_reference_time is not None:
            raise ValueError("生产环境不能设置 REPLAY_REFERENCE_TIME。")
        return self

    def resolve_operator_passcodes(self) -> dict[str, str]:
        """解析按账号独立配置的口令 JSON 映射。"""
        raw = self.operator_passcodes_json.strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("OPERATOR_PASSCODES_JSON 必须是合法的 JSON 对象。") from exc
        if not isinstance(parsed, dict):
            raise ValueError("OPERATOR_PASSCODES_JSON 必须是 {operator_id: passcode} 对象。")
        result: dict[str, str] = {}
        for k, v in parsed.items():
            if not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip():
                raise ValueError("OPERATOR_PASSCODES_JSON 中的账号与口令必须为非空字符串。")
            result[k.strip()] = v.strip()
        return result

    def resolve_auth_secret_key(self) -> str:
        """获取或原子生成本地开发密钥；生产环境缺失或弱密钥时立即拒绝启动。"""
        if self.auth_secret_key.strip():
            return validate_secret_key_strength(self.auth_secret_key)
        if self.app_env == "production":
            raise ValueError("APP_ENV=production 模式下必须显式配置环境变量 AUTH_SECRET_KEY。")
        dev_key_file = self.data_dir / ".dev_jwt_secret"
        dev_key_file.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(dev_key_file):
            if os.path.islink(dev_key_file):
                raise ValueError(f"拒绝读取符号链接开发密钥文件: {dev_key_file}")
            cached = dev_key_file.read_text(encoding="utf-8").strip()
            return validate_secret_key_strength(cached)

        generated = secrets.token_hex(32)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(dev_key_file, flags, 0o600)
        except FileExistsError:
            if os.path.islink(dev_key_file):
                raise ValueError(f"拒绝读取符号链接开发密钥文件: {dev_key_file}") from None
            cached = dev_key_file.read_text(encoding="utf-8").strip()
            return validate_secret_key_strength(cached)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(generated)
        except Exception:
            with contextlib.suppress(OSError):
                dev_key_file.unlink(missing_ok=True)
            raise
        logger.warning(
            "开发环境未配置 AUTH_SECRET_KEY，已在 %s 原子生成本地复用开发密钥（生产部署请务必通过环境变量注入）。",
            dev_key_file,
        )
        return generated


def get_settings() -> Settings:
    """获取当前配置实例。"""
    return Settings()
