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
import sys
from pathlib import Path
from typing import Any

from petro_alarm_agent.adapters import create_embedding_client
from petro_alarm_agent.agent.tool_calls import (
    _load_json_schemas,
    validate_tool_arguments_json_schema,
)
from petro_alarm_agent.config import get_settings
from petro_alarm_agent.exceptions import PetroAgentError
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.storage import create_repository
from petro_alarm_agent.tools import ReadonlyToolService

MCP_PROTOCOL_VERSION = "2024-11-05"

_TOOL_DESCRIPTIONS: dict[str, str] = {
    "resolve_device": "根据设备简称或别名，在值班员授权分区内通过 pg_trgm 相似度筛选候选设备列表。",
    "get_device_status": "按已确认的标准设备号查询最新上报运行状态、关键指标与近24小时告警汇总（只读）。",
    "get_recent_alarms": "按已确认的标准设备号查询近 N 小时历史告警记录明细（只读）。",
    "search_sop": "结合故障码精确匹配与 pgvector 语义检索石化检修规程段落及公开出处（只读）。",
}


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

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "petro-alarm-readonly-mcp", "version": "0.2.0"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            result = self.call_tool(str(params.get("name", "")), dict(params.get("arguments") or {}))
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def serve_stdio() -> None:
    settings = get_settings()
    embedding = create_embedding_client(settings)
    repo = create_repository(settings, embedding)
    tool_service = ReadonlyToolService(repo, reference_time=settings.replay_reference_time)
    operator = OperatorContext(operator_id="mcp_duty_a", role="duty_operator", allowed_zones=["ZONE_A"])
    server = PetroReadonlyMCPServer(tool_service, operator)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        response = server.handle_jsonrpc(json.loads(line))
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    _src = Path(__file__).resolve().parents[1]
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
    serve_stdio()
