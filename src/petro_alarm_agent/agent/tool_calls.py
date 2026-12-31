"""只接受业务只读工具的参数：使用 JSON Schema Draft-7 与 Pydantic 双重强校验。"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from petro_alarm_agent.adapters.llm import ToolDecision

try:
    from jsonschema import Draft7Validator
except ImportError:  # pragma: no cover
    Draft7Validator = None  # type: ignore[assignment]

_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "tool_calls.schema.json"


@lru_cache(maxsize=1)
def _load_json_schemas() -> dict[str, dict[str, Any]]:
    if not _SCHEMA_PATH.is_file():
        return {}
    raw = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    return dict(raw.get("definitions", {}))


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
    defs = _load_json_schemas()
    schema_def = defs.get(tool_name)
    if schema_def is None:
        return False
    if Draft7Validator is not None:
        validator = Draft7Validator(schema_def)
        # 剔除值为 None 且不在 required 里的可选字段之外，严格验证类型与模式
        return validator.is_valid(arguments)
    return True


def validate_decision(
    decision: ToolDecision,
    device_id: str | None,
    fault_code: str | None,
) -> tuple[str, dict[str, Any]]:
    """模型决定查询类型，先经 JSON Schema + Pydantic 参数校验，再校验设备号和故障码权限锚点。"""
    name = decision.action
    if name == "block_control_intent":
        return name, {}
    schema = _SCHEMAS.get(name)
    if schema is None:
        return "ask_clarification", {}
    if not validate_tool_arguments_json_schema(name, decision.arguments):
        return "ask_clarification", {}
    try:
        args = schema.model_validate(decision.arguments).model_dump()
    except ValidationError:
        return "ask_clarification", {}
    if "device_id" in args and args["device_id"].upper() != device_id:
        return "ask_clarification", {}
    if args.get("fault_code") and args["fault_code"].upper() != fault_code:
        return "ask_clarification", {}
    return name, args
