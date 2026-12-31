"""标准 Model Context Protocol (MCP) JSON-RPC 2.0 只读工具服务端（stdio 传输）。

面向支持 MCP 的 AI 客户端暴露 4 个带 RBAC 分区校验与 JSON Schema 约束的只读排障工具：
- resolve_device
- get_device_status
- get_recent_alarms
- search_sop

运行方式：
    python -m petro_alarm_agent.mcp_server
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, TextIO

from petro_alarm_agent.adapters import create_embedding_client
from petro_alarm_agent.agent.tool_calls import (
    _load_json_schemas,
    validate_tool_arguments_json_schema,
)
from petro_alarm_agent.auth import default_operator_registry
from petro_alarm_agent.config import Settings, get_settings
from petro_alarm_agent.exceptions import AuthenticationError, PetroAgentError
from petro_alarm_agent.logging_utils import setup_logging
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.storage import create_repository, seed_offline_if_empty
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService

logger = logging.getLogger("petro_alarm_agent.mcp")

MCP_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_MCP_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2024-11-05",
    "2025-03-26",
    "2025-11-25",
)
MAX_STDIO_LINE_CHARS = 256 * 1024

_TOOL_DESCRIPTIONS: dict[str, str] = {
    "resolve_device": "根据设备简称或别名，在值班员授权分区内通过 pg_trgm 相似度筛选候选设备列表。",
    "get_device_status": "按已确认的标准设备号查询最新上报运行状态、关键指标与近24小时告警汇总（只读）。",
    "get_recent_alarms": "按已确认的标准设备号查询近 N 小时历史告警记录明细（只读）。",
    "search_sop": "结合故障码精确匹配与 pgvector 语义检索石化检修规程段落及公开出处（只读）。",
}


def resolve_mcp_operator(
    settings: Settings,
    env_operator_id: str | None = None,
) -> OperatorContext:
    """按环境变量 MCP_OPERATOR_ID 绑定服务端操作员身份；生产环境禁止静默默认 ZONE_A。"""
    op_id = (
        env_operator_id if env_operator_id is not None else os.getenv("MCP_OPERATOR_ID", "")
    ).strip()
    registry = default_operator_registry()
    if not op_id:
        if settings.app_env == "production":
            raise ValueError(
                "APP_ENV=production 模式下启动 MCP 服务必须显式配置环境变量 MCP_OPERATOR_ID。"
            )
        logger.warning("开发环境未设置 MCP_OPERATOR_ID，回退使用默认只读值班账号 op_zone_a。")
        op_id = "op_zone_a"

    entry = registry.get(op_id)
    if entry is None or not entry.active:
        raise AuthenticationError(f"MCP_OPERATOR_ID 指向不存在或已停用的操作员账号: {op_id}")
    return OperatorContext(
        operator_id=entry.operator_id,
        role=entry.role,
        allowed_zones=list(entry.allowed_zones),
    )


class PetroReadonlyMCPServer:
    """无第三方 MCP SDK 强依赖的轻量标准 JSON-RPC 2.0 MCP 只读工具服务器。"""

    def __init__(self, tool_service: ReadonlyToolService, default_operator: OperatorContext) -> None:
        self._tools = tool_service
        self._operator = default_operator
        self._schemas = _load_json_schemas()

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": desc,
                "inputSchema": self._schemas.get(name, {"type": "object", "properties": {}}),
            }
            for name, desc in _TOOL_DESCRIPTIONS.items()
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in _TOOL_DESCRIPTIONS:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"未知或禁止的只读工具: {name}"}],
            }
        if not validate_tool_arguments_json_schema(name, arguments):
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"工具参数未通过 JSON Schema 校验: {name}"}],
            }
        try:
            if name == "resolve_device":
                data = [
                    c.model_dump()
                    for c in self._tools.resolve_device(
                        query=str(arguments["query"]), operator=self._operator
                    )
                ]
            elif name == "get_device_status":
                data = self._tools.get_device_status(
                    device_id=str(arguments["device_id"]), operator=self._operator, compact=True
                )
            elif name == "get_recent_alarms":
                data = self._tools.get_recent_alarms(
                    device_id=str(arguments["device_id"]),
                    operator=self._operator,
                    hours=int(arguments.get("hours", 24)),
                    compact=True,
                )
            else:
                data = [
                    h.model_dump()
                    for h in self._tools.search_sop(
                        query=str(arguments["query"]),
                        fault_code=arguments.get("fault_code"),
                        operator=self._operator,
                    )
                ]
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
            }
        except PetroAgentError as exc:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"[{exc.error_code}] {exc.message}"}],
            }

    def handle_jsonrpc(self, request: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
        req_id = request.get("id")
        method = request.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }
        raw_params = request.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
            }

        if method == "notifications/initialized" or (
            method.startswith("notifications/") and "id" not in request
        ):
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "initialize":
            requested_ver = params.get("protocolVersion")
            negotiated = (
                requested_ver
                if isinstance(requested_ver, str)
                and requested_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "petro-alarm-readonly-mcp", "version": "0.2.0"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            raw_args = params.get("arguments")
            if raw_args is None:
                args: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: arguments must be object"},
                }
            try:
                result = self.call_tool(str(params.get("name", "")), args)
                return {"jsonrpc": "2.0", "id": req_id, "result": result}
            except Exception as exc:
                logger.exception("MCP tools/call 内部异常: %s", exc)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": "Internal server error"},
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def process_stdio_stream(
    server: PetroReadonlyMCPServer,
    stdin: TextIO,
    stdout: TextIO,
    *,
    max_line_chars: int = MAX_STDIO_LINE_CHARS,
) -> None:
    """容错读取 stdio JSON-RPC 行流：限制单行长度、捕获畸形 JSON 与异常而不崩溃退出。"""
    while True:
        chunk = stdin.readline(max_line_chars + 1)
        if not chunk:
            break
        if len(chunk) > max_line_chars and not chunk.endswith("\n"):
            # 丢弃该超长行剩余部分，防止内存耗尽
            while True:
                rest = stdin.readline(max_line_chars)
                if not rest or rest.endswith("\n"):
                    break
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": f"Request line exceeds maximum length ({max_line_chars} chars)",
                },
            }
            stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
            stdout.flush()
            continue

        line = chunk.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc.msg}"},
            }
            stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
            stdout.flush()
            continue

        try:
            response = server.handle_jsonrpc(payload)
        except Exception as exc:
            logger.exception("MCP stdio 处理未捕获异常: %s", exc)
            req_id = payload.get("id") if isinstance(payload, dict) else None
            response = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": "Internal server error"},
            }
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


def serve_stdio() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    operator = resolve_mcp_operator(settings)
    embedding = create_embedding_client(settings)
    repo = create_repository(settings, embedding)
    seed_offline_if_empty(repo, settings)
    audit = AuditStore(settings.data_dir / "audit_trail.sqlite3")
    tool_service = ReadonlyToolService(
        repo, audit_store=audit, reference_time=settings.replay_reference_time
    )
    server = PetroReadonlyMCPServer(tool_service, operator)
    process_stdio_stream(server, sys.stdin, sys.stdout)


if __name__ == "__main__":
    _src = Path(__file__).resolve().parents[1]
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
    serve_stdio()
