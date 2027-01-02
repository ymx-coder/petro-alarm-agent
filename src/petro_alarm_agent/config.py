"""集中式配置管理（基于 Pydantic Settings）。"""

from __future__ import annotations

import contextlib
import importlib.resources as importlib_resources
import ipaddress
import json
import logging
import os
import secrets
import stat
import sys
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PACKAGE_DIR = Path(__file__).resolve().parent
# 仅为兼容旧导入保留；可写数据路径不得再无条件按 parents[2] 推导（85）：
# wheel 安装时 parents[2] 落在 site-packages 上层，data_dir 会指向库目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("petro_alarm_agent.config")

_APP_DIR_NAME = "petro-alarm-agent"

MIN_SECRET_LENGTH = 32
MIN_SECRET_UNIQUE_CHARS = 8
MIN_PASSCODE_LENGTH = 4
MAX_PASSCODE_LENGTH = 128
KNOWN_OPERATOR_IDS: frozenset[str] = frozenset(
    {"op_zone_a", "op_zone_b", "op_zone_c", "op_zone_d", "sup_ab", "admin_chief", "op_disabled"}
)
MIN_THINKING_MAX_TOKENS = 512


def running_from_source_tree(package_dir: Path | None = None) -> bool:
    """包是否位于源码树 ``<root>/src/petro_alarm_agent`` 内（而非 site-packages）。

    判据须同时成立：父目录名为 ``src``、源码根有 ``pyproject.toml``、
    且 ``<root>/src/<包名>`` 正是当前包目录。wheel 解包到任意目录、
    或把包目录拷到别处，都不会误判为源码树。
    """
    pkg = (package_dir or _PACKAGE_DIR).resolve()
    if pkg.parent.name != "src":
        return False
    root = pkg.parent.parent
    return (root / "pyproject.toml").is_file() and (root / "src" / pkg.name) == pkg


def _is_abs_for_platform(raw: str, expanded: Path, plat: str) -> bool:
    """按目标平台判断配置路径是否为绝对路径（兼容 Windows 宿主上处理 POSIX 绝对路径）。"""
    if expanded.is_absolute() or raw.startswith("/"):
        return True
    return bool(
        plat.startswith("win")
        and (
            raw.startswith("\\\\")
            or (len(raw) >= 3 and raw[0].isalpha() and raw[1] == ":" and raw[2] in ("/", "\\"))
        )
    )


def user_data_dir(
    *,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
) -> Path:
    """wheel 安装时的默认可写用户数据目录（不创建目录，仅计算路径）。"""
    env = os.environ if environ is None else environ
    plat = sys.platform if platform is None else platform
    home_dir = Path.home() if home is None else home
    if plat.startswith("win"):
        local_app_data = (env.get("LOCALAPPDATA") or "").strip()
        expanded = Path(local_app_data).expanduser() if local_app_data else None
        base = (
            expanded
            if expanded is not None and _is_abs_for_platform(local_app_data, expanded, plat)
            else home_dir / "AppData" / "Local"
        )
        return base / _APP_DIR_NAME
    if plat == "darwin":
        return home_dir / "Library" / "Application Support" / _APP_DIR_NAME
    xdg_data_home = (env.get("XDG_DATA_HOME") or "").strip()
    expanded = Path(xdg_data_home).expanduser() if xdg_data_home else None
    base = (
        expanded
        if expanded is not None and _is_abs_for_platform(xdg_data_home, expanded, plat)
        else home_dir / ".local" / "share"
    )
    return base / _APP_DIR_NAME


def default_data_dir(
    *,
    package_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
) -> Path:
    """默认可写数据目录（85）。

    优先级：``DATA_DIR`` 环境变量 > 源码树内运行的项目 ``data/`` >
    用户数据目录（``~/.local/share/petro-alarm-agent`` /
    ``%LOCALAPPDATA%\\petro-alarm-agent``）。显式传入的 Settings 字段
    由 pydantic 保证优先于环境变量与本默认值。
    """
    env = os.environ if environ is None else environ
    configured = (env.get("DATA_DIR") or "").strip()
    if configured:
        return Path(configured).expanduser()
    pkg = (package_dir or _PACKAGE_DIR).resolve()
    if running_from_source_tree(pkg):
        return pkg.parent.parent / "data"
    return user_data_dir(environ=env, platform=platform, home=home)


def default_offline_db_path(
    *,
    package_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
) -> Path:
    """离线库默认落点与 data_dir 同源，避免 wheel 下一处进用户目录一处进库目录。"""
    return (
        default_data_dir(
            package_dir=package_dir, environ=environ, platform=platform, home=home
        )
        / "petro_alarm.sqlite3"
    )


def bundled_resource_path(*parts: str) -> Path:
    """包内只读资源路径（importlib.resources 定位，禁止向其写入）。"""
    resource = importlib_resources.files("petro_alarm_agent").joinpath(*parts)
    return Path(str(resource))


def default_prompts_dir(
    *,
    package_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """默认提示词目录：源码树用项目 ``prompts/``，wheel 用包内只读资源。

    ``PROMPTS_DIR`` 环境变量优先；加载器在目录缺失时还会再回退
    importlib.resources，故 zip 形式安装下路径不可直接打开也不致命。
    """
    env = os.environ if environ is None else environ
    configured = (env.get("PROMPTS_DIR") or "").strip()
    if configured:
        return Path(configured).expanduser()
    pkg = (package_dir or _PACKAGE_DIR).resolve()
    if running_from_source_tree(pkg):
        return pkg.parent.parent / "prompts"
    if package_dir is None:
        return bundled_resource_path("resources", "prompts")
    # 注入的假包目录（测试模拟 site-packages）：资源就在包内 resources/ 下
    return pkg / "resources" / "prompts"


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


def validate_passcode_config(value: str, *, field_name: str) -> str:
    """校验配置口令与登录 schema 一致：非空时长度 4-128 且首尾无空白（不静默 strip）。"""
    if not value:
        return value
    if value != value.strip():
        raise ValueError(f"{field_name} 口令首尾不得包含空白字符，请修正配置而非依赖自动裁剪。")
    if not MIN_PASSCODE_LENGTH <= len(value) <= MAX_PASSCODE_LENGTH:
        raise ValueError(
            f"{field_name} 口令长度必须在 {MIN_PASSCODE_LENGTH}-{MAX_PASSCODE_LENGTH} "
            "个字符之间（与登录接口 schema 一致），否则配置了也无法登录。"
        )
    return value


def parse_trusted_proxies(
    raw: str,
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    """解析可信代理配置（逗号分隔 IP/CIDR）；空配置表示不采信任何转发头。"""
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError as exc:
            raise ValueError(f"TRUSTED_PROXIES 包含非法 IP/CIDR: {item}") from exc
    return tuple(networks)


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
    # 可信反向代理 IP/CIDR（逗号分隔）；默认空 = 永不采信 X-Forwarded-For
    trusted_proxies: str = Field(default="")

    # 认证与聊天接口内存滑动窗口限流及并发控制（设为 0 可在特定压测中显式关闭限流）
    auth_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    auth_rate_limit_max_attempts: int = Field(default=30, ge=0, le=10000)
    auth_lockout_threshold: int = Field(default=5, ge=0, le=1000)
    auth_lockout_seconds: int = Field(default=60, ge=1, le=3600)
    chat_rate_limit_per_minute: int = Field(default=60, ge=0, le=10000)
    chat_max_concurrency: int = Field(default=16, ge=1, le=512)
    chat_queue_timeout_seconds: float = Field(default=10.0, gt=0.0, le=300.0)
    api_rate_limit_per_minute: int = Field(default=120, ge=0, le=100000)
    api_max_concurrency: int = Field(default=64, ge=1, le=1024)
    unauth_audit_rate_limit_per_minute: int = Field(default=60, ge=0, le=100000)

    storage_backend: Literal["auto", "postgres", "offline"] = Field(default="auto")
    database_url: str = Field(default="")
    # 可写路径默认按安装形态推导（85）：源码树保持项目 data/，wheel 进用户数据
    # 目录；DATA_DIR/OFFLINE_DB_PATH/PROMPTS_DIR 环境变量与显式字段均优先。
    offline_db_path: Path = Field(default_factory=default_offline_db_path)
    session_db_path: Path | None = Field(default=None)
    data_dir: Path = Field(default_factory=default_data_dir)
    prompts_dir: Path = Field(default_factory=default_prompts_dir)

    # 只有开发回放使用固定时钟。实时服务按服务器 UTC 时钟截取告警窗口。
    replay_reference_time: AwareDatetime | None = None
    session_ttl_seconds: int = Field(default=1800, ge=1, le=86400)
    max_sessions: int = Field(default=1000, ge=1, le=100000)
    max_sessions_per_operator: int = Field(default=100, ge=1, le=10000)

    prompt_version: str = Field(default="v2_final")
    max_recent_messages: int = Field(default=2, ge=1, le=10)
    sop_top_k: int = Field(default=5, ge=1, le=20)
    # 嵌入式调用保留手动选码，Compose值班台显式开启按告警等级确定排查重点。
    alarm_focus_mode: Literal["manual", "priority"] = "manual"

    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8080, ge=1, le=65535)

    @field_validator("session_db_path", mode="before")
    @classmethod
    def _empty_session_db_path(cls, value: object) -> object:
        # Optional persistence: an empty environment value must not become Path(".").
        return None if value == "" else value

    @model_validator(mode="after")
    def validate_cross_fields(self) -> Settings:
        if self.app_env == "production" and self.replay_reference_time is not None:
            raise ValueError("生产环境不能设置 REPLAY_REFERENCE_TIME。")
        # 显式给了 data_dir 却没给 offline_db_path 时，离线库跟随 data_dir（85），
        # 不再一半落用户目录、一半落源码树/库目录。
        if "offline_db_path" not in self.model_fields_set and (
            "data_dir" in self.model_fields_set
        ):
            self.offline_db_path = self.data_dir / "petro_alarm.sqlite3"
        self.llm_model = self.llm_model.strip()
        if not self.llm_model:
            raise ValueError("LLM_MODEL 不能为空。")
        self.embedding_model = self.embedding_model.strip()
        if not self.embedding_model:
            raise ValueError("EMBEDDING_MODEL 不能为空。")
        self.llm_base_url = self.llm_base_url.strip()
        self.embedding_base_url = self.embedding_base_url.strip()
        if self.llm_mode == "openai" and not self.llm_base_url:
            raise ValueError("LLM_MODE=openai 时必须配置 LLM_BASE_URL。")
        if self.embedding_mode == "openai" and not self.embedding_base_url:
            raise ValueError("EMBEDDING_MODE=openai 时必须配置 EMBEDDING_BASE_URL。")
        if self.llm_enable_thinking and self.llm_max_tokens < MIN_THINKING_MAX_TOKENS:
            raise ValueError(
                "LLM_ENABLE_THINKING=true 时 LLM_MAX_TOKENS 不得小于 "
                f"{MIN_THINKING_MAX_TOKENS}（推理段会先耗尽过小上限并截断正文）。"
            )
        validate_passcode_config(self.demo_operator_passcode, field_name="DEMO_OPERATOR_PASSCODE")
        validate_passcode_config(self.admin_demo_passcode, field_name="ADMIN_DEMO_PASSCODE")
        explicit = self.resolve_operator_passcodes()
        admin_pc = explicit.get("admin_chief", self.admin_demo_passcode)
        others = {self.demo_operator_passcode} | {
            v for k, v in explicit.items() if k != "admin_chief"
        }
        if admin_pc and admin_pc in others:
            raise ValueError("管理员口令不得与普通操作员口令相同。")
        parse_trusted_proxies(self.trusted_proxies)
        return self

    def resolve_operator_passcodes(self) -> dict[str, str]:
        """解析按账号独立配置的口令 JSON 映射，未知账号/键碰撞/口令不合规直接报错。"""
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
            if not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v:
                raise ValueError("OPERATOR_PASSCODES_JSON 中的账号与口令必须为非空字符串。")
            operator_id = k.strip()
            if operator_id in result:
                raise ValueError(
                    f"OPERATOR_PASSCODES_JSON 账号键 strip 后重复: {operator_id}，拒绝静默覆盖。"
                )
            if operator_id not in KNOWN_OPERATOR_IDS:
                raise ValueError(
                    f"OPERATOR_PASSCODES_JSON 包含未知操作员账号: {operator_id}，拒绝静默忽略。"
                )
            result[operator_id] = validate_passcode_config(
                v, field_name=f"OPERATOR_PASSCODES_JSON[{operator_id}]"
            )
        return result

    def resolve_auth_secret_key(self) -> str:
        """获取或原子生成本地开发密钥；生产环境缺失或弱密钥时立即拒绝启动。"""
        if self.auth_secret_key.strip():
            return validate_secret_key_strength(self.auth_secret_key)
        if self.app_env == "production":
            raise ValueError("APP_ENV=production 模式下必须显式配置环境变量 AUTH_SECRET_KEY。")
        dev_key_file = self.data_dir / ".dev_jwt_secret"
        dev_key_file.parent.mkdir(parents=True, exist_ok=True)
        with _dev_key_file_lock(dev_key_file):
            cached = _read_dev_key_file(dev_key_file)
            if cached is not None:
                try:
                    return validate_secret_key_strength(cached)
                except ValueError:
                    logger.warning("开发密钥文件 %s 内容为空或不完整，已原子重建。", dev_key_file)
                    return _atomic_write_dev_key(dev_key_file, replace=True)
            return _atomic_write_dev_key(dev_key_file, replace=False)


@contextlib.contextmanager
def _dev_key_file_lock(dev_key_file: Path) -> Iterator[None]:
    """开发密钥读/建/重建全程持文件锁，消除多进程竞态（无 fcntl 平台降级为无锁）。"""
    lock_path = dev_key_file.with_name(dev_key_file.name + ".lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        yield
        return
    try:
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        yield
    finally:
        os.close(fd)


def _read_dev_key_file(dev_key_file: Path) -> str | None:
    """安全读取开发密钥：拒绝链接/FIFO/目录等非普通文件，防阻塞与符号链接劫持。"""
    if os.path.islink(dev_key_file):
        raise ValueError(f"拒绝读取符号链接开发密钥文件: {dev_key_file}")
    try:
        st = os.lstat(dev_key_file)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"拒绝读取符号链接开发密钥文件: {dev_key_file}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"开发密钥路径不是普通文件，拒绝读取: {dev_key_file}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(dev_key_file, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"开发密钥路径不是普通文件，拒绝读取: {dev_key_file}")
        if fst.st_mode & 0o077 and hasattr(os, "fchmod"):
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
        raw = os.read(fd, 4096)
    finally:
        os.close(fd)
    return raw.decode("utf-8", "replace").strip()


def _fsync_dir(directory: Path) -> None:
    with contextlib.suppress(OSError):
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def _atomic_write_dev_key(dev_key_file: Path, *, replace: bool) -> str:
    """临时文件写满 fsync 后原子落位：新建用 link 防覆盖竞态，重建用 rename 原子替换。"""
    generated = secrets.token_hex(32)
    fd, tmp_name = tempfile.mkstemp(
        dir=dev_key_file.parent, prefix=".dev_jwt_secret.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        if hasattr(os, "fchmod"):
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
        fd_owned = False
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(generated)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(tmp_path, dev_key_file)
        else:
            try:
                os.link(tmp_path, dev_key_file)
            except FileExistsError:
                cached = _read_dev_key_file(dev_key_file)
                if cached is not None:
                    return validate_secret_key_strength(cached)
                raise
        _fsync_dir(dev_key_file.parent)
    finally:
        if fd_owned:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
    logger.warning(
        "开发环境未配置 AUTH_SECRET_KEY，已在 %s 原子生成本地复用开发密钥（生产部署请务必通过环境变量注入）。",
        dev_key_file,
    )
    return generated


def get_settings() -> Settings:
    """获取当前配置实例。"""
    return Settings()
