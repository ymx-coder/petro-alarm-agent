"""多版本提示词与工具描述加载器（支持 v0_baseline / v1_refined / v2_final 回归对照）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_prompt_bundle(prompts_dir: Path, version: str = "v2_final") -> dict[str, Any]:
    """从 prompts 目录加载指定版本的系统提示词与 JSON Schema 工具定义。"""
    target = Path(prompts_dir) / f"{version}.json"
    if not target.exists():
        raise FileNotFoundError(f"提示词版本文件不存在: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if "system_prompt" not in data or "tools" not in data:
        raise ValueError(f"提示词配置文件缺少必要字段: {target}")
    return data
