"""多版本提示词与工具描述加载器（支持 v0_baseline / v1_refined / v2_final 回归对照）。"""

from __future__ import annotations

import copy
import importlib.resources as importlib_resources
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_PROMPT_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_prompt_version(version: str) -> str:
    """严格校验提示词版本号，防止路径穿越。"""
    if not isinstance(version, str) or not _PROMPT_VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"非法提示词版本标识: {version!r}，仅允许字母、数字、下划线与连字符。")
    return version


def _validate_bundle(data: Any, source_label: str) -> dict[str, Any]:
    if not isinstance(data, dict) or "system_prompt" not in data or "tools" not in data:
        raise ValueError(f"提示词配置文件缺少必要字段: {source_label}")
    if not isinstance(data["system_prompt"], str) or not isinstance(data["tools"], list):
        raise ValueError(f"提示词配置文件字段类型非法: {source_label}")
    return data


@lru_cache(maxsize=32)
def _load_bundle_cached(
    prompts_dir_str: str, version: str, mtime_ns: int, size: int
) -> dict[str, Any]:
    # mtime_ns/size 参与缓存键：提示词文件更新后旧缓存自动失效，无需重启进程。
    _ = (mtime_ns, size)
    base_dir = Path(prompts_dir_str).resolve()
    target = (base_dir / f"{version}.json").resolve()
    if target.parent != base_dir:
        raise ValueError(f"提示词路径越界: {version!r}")
    if target.is_file():
        data = json.loads(target.read_text(encoding="utf-8"))
        return _validate_bundle(data, str(target))
    if base_dir.is_dir():
        # 目录在而文件被删/挂载丢失：报错保留上一版，禁止静默换内置提示词（极限#16）
        raise FileNotFoundError(f"提示词版本文件不存在: {target}")

    # 非 editable wheel 安装环境下，自动回退到包内随附提示词资源
    bundled = importlib_resources.files("petro_alarm_agent").joinpath(
        "resources", "prompts", f"{version}.json"
    )
    if bundled.is_file():
        data = json.loads(bundled.read_text(encoding="utf-8"))
        return _validate_bundle(data, f"package://resources/prompts/{version}.json")

    raise FileNotFoundError(f"提示词版本文件不存在: {target}")


def load_prompt_bundle(prompts_dir: Path, version: str = "v2_final") -> dict[str, Any]:
    """从 prompts 目录或内置包资源加载指定版本的系统提示词与工具定义，返回深拷贝防缓存污染。

    每次调用先 stat 目标文件，把 mtime/size 带入缓存键，文件被更新后立即读到新内容。
    """
    clean_version = _validate_prompt_version(version)
    base_dir = Path(prompts_dir).resolve()
    target = base_dir / f"{clean_version}.json"
    try:
        stat = target.stat()
        mtime_ns, size = stat.st_mtime_ns, stat.st_size
    except OSError:
        mtime_ns, size = -1, -1
    cached = _load_bundle_cached(str(base_dir), clean_version, mtime_ns, size)
    return copy.deepcopy(cached)
