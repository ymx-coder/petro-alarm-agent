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
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TextIO

from petro_alarm_agent.adapters import create_embedding_client
from petro_alarm_agent.agent.tool_calls import (
    _load_json_schemas,
    validate_tool_arguments_json_schema,
)
from petro_alarm_agent.auth import default_operator_registry
from petro_alarm_agent.config import Settings, get_settings
from petro_alarm_agent.exceptions import AuthenticationError, AuthorizationError, PetroAgentError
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
# 超长行丢弃上限：超过后无法再同步到行边界，直接终止流而非无限拖住
MAX_DISCARD_CHARS = 4 * 1024 * 1024


def sanitize_mcp_text(text: str) -> str:
    """替换孤代理字符，避免输出 encode 阶段崩溃（合法代理对已由 JSON 解析合并）。"""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def sanitize_mcp_payload(value: Any) -> Any:
    """递归消毒响应中的字符串（含键与请求 id 回显）。"""
    if isinstance(value, str):
        return sanitize_mcp_text(value)
    if isinstance(value, dict):
        return {
            sanitize_mcp_text(k) if isinstance(k, str) else k: sanitize_mcp_payload(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_mcp_payload(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _dumps_mcp(payload: Any) -> str:
    return json.dumps(sanitize_mcp_payload(payload), ensure_ascii=False, allow_nan=False)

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
        # 握手状态机：new -> awaiting_initialized -> ready
        self._state = "new"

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
                raw_hours = arguments.get("hours", 24)
                if isinstance(raw_hours, bool) or not isinstance(raw_hours, int):
                    return {"isError": True, "content": [{"type": "text", "text": "hours 必须为整数。"}]}
                data = self._tools.get_recent_alarms(
                    device_id=str(arguments["device_id"]),
                    operator=self._operator,
                    hours=raw_hours,
                    compact=True,
                    limit=200,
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
                "content": [{"type": "text", "text": _dumps_mcp(data)}],
            }
        except PetroAgentError as exc:
            msg = (
                "越权访问被拒绝：当前操作员无权访问目标资源或分区。"
                if isinstance(exc, AuthorizationError)
                else exc.message
            )
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"[{exc.error_code}] {msg}"}],
            }

    def handle_jsonrpc(self, request: Any) -> dict[str, Any] | None:
        """JSON-RPC 分发 + MCP 握手状态机。

        - 通知（无 id）永不回复；notifications/initialized 推进状态机；
        - 带 id 的 notifications/* 是请求，必须回复错误；
        - initialize 只能成功一次，重复 initialize 回复错误；
        - initialize 前 tools/list、tools/call 拒绝（ping 除外，规范允许）；
        - initialize 成功后即可调用工具，initialized 通知到达后进入 ready。
        """
        if not isinstance(request, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
        is_request = "id" in request
        req_id = sanitize_mcp_payload(request.get("id"))
        method = request.get("method")
        if request.get("jsonrpc") != "2.0":
            if not is_request:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: jsonrpc must be 2.0"},
            }
        if not isinstance(method, str) or not method:
            if not is_request:
                return None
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
            if not is_request:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
            }

        if method.startswith("notifications/"):
            if is_request:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method not found: {method} is a notification",
                    },
                }
            if method == "notifications/initialized" and self._state == "awaiting_initialized":
                self._state = "ready"
            return None
        if not is_request:
            # initialize/tools 等方法以通知形式发送不产生回复、也不推进状态机
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "initialize":
            if self._state != "new":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32600, "message": "Server already initialized"},
                }
            requested_ver = params.get("protocolVersion")
            negotiated = (
                requested_ver
                if isinstance(requested_ver, str)
                and requested_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            self._state = "awaiting_initialized"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "petro-alarm-readonly-mcp", "version": "0.2.0"},
                },
            }
        if method in ("tools/list", "tools/call") and self._state == "new":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32002,
                    "message": "Server not initialized: send initialize first",
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": sanitize_mcp_payload({"tools": self.list_tools()}),
            }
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
                result = self.call_tool(sanitize_mcp_text(str(params.get("name", ""))), args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": sanitize_mcp_payload(result),
                }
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
            "error": {
                "code": -32601,
                "message": sanitize_mcp_text(f"Method not found: {method}"),
            },
        }


def process_stdio_stream(
    server: PetroReadonlyMCPServer,
    stdin: TextIO,
    stdout: TextIO,
    *,
    max_line_chars: int = MAX_STDIO_LINE_CHARS,
    max_discard_chars: int = MAX_DISCARD_CHARS,
) -> None:
    """容错读取 stdio JSON-RPC 行流。

    单行内容上限为 max_line_chars（不含换行符，恰好等于上限合法）；
    超限立即回复错误再丢弃至换行，丢弃总量超过 max_discard_chars 则终止流，
    避免无换行洪泛无限拖住进程。输出统一消毒孤代理字符。
    """

    write_lock = threading.Lock()
    in_flight_lock = threading.Lock()
    in_flight: set[Any] = set()

    def write_payload(payload: dict[str, Any]) -> bool:
        with write_lock:
            try:
                stdout.write(_dumps_mcp(payload) + "\n")
                stdout.flush()
            except (BrokenPipeError, OSError):
                return False
        return True

    def _discard_done(fut: Any) -> None:
        with in_flight_lock:
            in_flight.discard(fut)

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcp-tool") as executor:
        while True:
            # 多读 1 字符以区分“恰好上限+换行”（合法）与“超过上限”（超限）
            chunk = stdin.readline(max_line_chars + 2)
            if not chunk:
                break
            content_len = len(chunk) - 1 if chunk.endswith("\n") else len(chunk)
            if content_len > max_line_chars:
                if not write_payload(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Request line exceeds maximum length ({max_line_chars} chars)",
                        },
                    }
                ):
                    return
                if chunk.endswith("\n"):
                    continue
                discarded = len(chunk)
                while True:
                    if discarded > max_discard_chars:
                        # 丢弃超限仍未见换行：无法再同步，终止流
                        return
                    rest = stdin.readline(max_line_chars + 2)
                    if not rest:
                        return
                    discarded += len(rest)
                    if rest.endswith("\n"):
                        break
                continue

            line = chunk.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except (json.JSONDecodeError, RecursionError) as exc:
                err_msg = (
                    exc.msg
                    if isinstance(exc, json.JSONDecodeError)
                    else "JSON nesting depth exceeded"
                )
                if not write_payload(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {err_msg}"},
                    }
                ):
                    return
                continue

            if isinstance(payload, dict) and payload.get("method") == "tools/call" and "id" in payload:
                def _run(req: Any = payload) -> None:
                    try:
                        resp = server.handle_jsonrpc(req)
                    except Exception:
                        resp = {
                            "jsonrpc": "2.0",
                            "id": req.get("id"),
                            "error": {"code": -32603, "message": "Internal server error"},
                        }
                    if resp is not None:
                        write_payload(resp)

                fut = executor.submit(_run)
                with in_flight_lock:
                    in_flight.add(fut)
                fut.add_done_callback(_discard_done)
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
            if response is not None and not write_payload(response):
                return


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
