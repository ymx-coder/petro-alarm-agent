"""只接受业务只读工具的参数：使用 JSON Schema Draft-7 与 Pydantic 双重强校验。"""

from __future__ import annotations

import copy
import importlib.resources as importlib_resources
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from petro_alarm_agent.adapters.llm import ToolDecision

logger = logging.getLogger("petro_alarm_agent.agent.tool_calls")

try:
    from jsonschema import Draft7Validator
except ImportError:  # pragma: no cover
    Draft7Validator = None  # type: ignore[assignment]

_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "tool_calls.schema.json"


@lru_cache(maxsize=1)
def _load_json_schemas_cached() -> dict[str, dict[str, Any]]:
    raw: dict[str, Any] | None = None
    if _SCHEMA_PATH.is_file():
        raw = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    else:
        bundled = importlib_resources.files("petro_alarm_agent").joinpath(
            "resources", "schemas", "tool_calls.schema.json"
        )
        if bundled.is_file():
            raw = json.loads(bundled.read_text(encoding="utf-8"))

    if not isinstance(raw, dict):
        logger.error("缺失只读工具 JSON Schema 定义文件: %s", _SCHEMA_PATH)
        raise RuntimeError(f"缺失只读工具 JSON Schema 定义文件: {_SCHEMA_PATH}")

    defs = raw.get("definitions")
    if not isinstance(defs, dict) or not defs:
        logger.error("只读工具 JSON Schema 文件缺少有效的 definitions 字段。")
        raise RuntimeError("只读工具 JSON Schema 文件缺少有效的 definitions 字段。")
    return dict(defs)


def _load_json_schemas() -> dict[str, dict[str, Any]]:
    """返回只读工具 JSON Schema 深拷贝，防止调用方修改缓存。"""
    return copy.deepcopy(_load_json_schemas_cached())


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class _Resolve(_Arguments):
    query: str = Field(min_length=1, max_length=128)


class _Status(_Arguments):
    device_id: str = Field(min_length=1, max_length=64)


class _Alarms(_Status):
    hours: int = Field(default=24, ge=1, le=168)


class _Search(_Arguments):
    query: str = Field(min_length=1, max_length=500)
    fault_code: str | None = Field(default=None, max_length=64)


_SCHEMAS: dict[str, type[_Arguments]] = {
    "resolve_device": _Resolve,
    "get_device_status": _Status,
    "get_recent_alarms": _Alarms,
    "search_sop": _Search,
}


def validate_tool_arguments_json_schema(tool_name: str, arguments: dict[str, Any]) -> bool:
    """使用 schemas/tool_calls.schema.json (Draft-7) 校验只读工具调用参数。"""
    if not isinstance(arguments, dict):
        return False
    if Draft7Validator is None:
        logger.error("未安装 jsonschema 依赖，拒绝静默放行工具调用参数校验。")
        raise RuntimeError("未安装 jsonschema 依赖，无法执行只读工具 JSON Schema 校验。")
    defs = _load_json_schemas_cached()
    schema_def = defs.get(tool_name)
    if schema_def is None:
        return False
    validator = Draft7Validator(schema_def)
    return bool(validator.is_valid(arguments))


def validate_decision(
    decision: ToolDecision,
    device_id: str | None,
    fault_code: str | None,
) -> tuple[str, dict[str, Any]]:
    """模型决定查询类型，先经 JSON Schema + Pydantic 参数校验，再校验设备号和故障码权限锚点。"""
    name = decision.action
    if name == "block_control_intent":
        raw_category = decision.arguments.get("category")
        category = (
            raw_category.strip()
            if isinstance(raw_category, str) and raw_category.strip()
            and raw_category.strip().lower() not in {"none", "null"}
            else "device_control"
        )
        return name, {"category": category[:64]}
    schema = _SCHEMAS.get(name)
    if schema is None:
        return "ask_clarification", {}
    if not validate_tool_arguments_json_schema(name, decision.arguments):
        return "ask_clarification", {}
    try:
        args = schema.model_validate(decision.arguments).model_dump()
    except ValidationError:
        return "ask_clarification", {}
    normalized_device = device_id.strip().upper() if device_id else None
    normalized_code = fault_code.strip().upper() if fault_code else None
    if "device_id" in args and args["device_id"].upper() != normalized_device:
        return "ask_clarification", {}
    if args.get("fault_code") and args["fault_code"].upper() != normalized_code:
        return "ask_clarification", {}
    return name, args
