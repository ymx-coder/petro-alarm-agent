"""异步 SSE 流式响应、asyncio 取消传播、JSON Schema 参数校验、持久化会话与 MCP 工具服务回归测试。"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from pathlib import Path

import httpx
import pytest

from petro_alarm_agent.adapters import OfflineSchemaRouterLLM
from petro_alarm_agent.agent import AlarmTroubleshootingAgent
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.agent.tool_calls import validate_tool_arguments_json_schema
from petro_alarm_agent.api.app import create_app
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import Settings
from petro_alarm_agent.mcp_server import PetroReadonlyMCPServer
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools import ReadonlyToolService


@pytest.mark.asyncio
async def test_async_sse_stream_and_web_console(seeded_repo, tmp_path: Path) -> None:
    cfg = Settings(
        app_env="development",
        llm_mode="mock",
        embedding_mode="offline",
        storage_backend="offline",
        data_dir=tmp_path,
        session_db_path=tmp_path / "sessions.sqlite3",
    )
    auth = AuthService(
        secret_key="async-test-hs256-secret-key-32-bytes!",
        demo_passcode="async-demo-pin",
    )
    audit = AuditStore(tmp_path / "audit.sqlite3")
    app = create_app(
        settings=cfg,
        repository=seeded_repo,
        llm_client=OfflineSchemaRouterLLM(),
        audit_store=audit,
        auth_service=auth,
    )
    token = auth.issue_token_for_operator("op_zone_a")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ui_resp = await client.get("/")
        assert ui_resp.status_code == 200
        assert "只读 SSE 控制台" in ui_resp.text

        async with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"session_id": "async-sse-01", "message": "帮我立刻远程停泵 P-101A"},
            headers={"Authorization": f"Bearer {token}"},
        ) as resp:
            assert resp.status_code == 200
            body = await resp.aread()
        text = body.decode("utf-8")
        assert "event: interrupt_required" in text
        assert "人工处理提示" in text


@pytest.mark.asyncio
async def test_async_sse_cancellation_propagates_with_shield_cleanup(
    seeded_repo, tmp_path: Path
) -> None:
    cfg = Settings(app_env="development", llm_mode="mock", storage_backend="offline", data_dir=tmp_path)
    audit = AuditStore(tmp_path / "audit.sqlite3")
    tools = ReadonlyToolService(seeded_repo, audit_store=audit)
    agent = AlarmTroubleshootingAgent(
        settings=cfg,
        tool_service=tools,
        llm_client=OfflineSchemaRouterLLM(),
        audit_store=audit,
    )
    op = OperatorContext(operator_id="op_zone_a", role="duty_operator", allowed_zones=["ZONE_A"])
    cleanup_done = asyncio.Event()
    started = asyncio.Event()

    async def consumer() -> None:
        async with aclosing(
            agent.stream_turn_events(
                session_id="cancel-sse-01",
                user_message="查一下 P-101A 实时状态",
                operator=op,
                cleanup_done=cleanup_done,
            )
        ) as stream:
            async for event_name, _ in stream:
                if event_name == "answer_chunk":
                    started.set()
                    await asyncio.sleep(10)

    task = asyncio.create_task(consumer())
    await asyncio.wait_for(started.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleanup_done.is_set()


def test_json_schema_tool_argument_validation() -> None:
    assert validate_tool_arguments_json_schema("resolve_device", {"query": "进料泵"})
    assert validate_tool_arguments_json_schema("get_device_status", {"device_id": "P-101A"})
    assert validate_tool_arguments_json_schema("get_recent_alarms", {"device_id": "P-101A", "hours": 24})
    assert not validate_tool_arguments_json_schema("get_device_status", {"device_id": "BAD/ID"})
    assert not validate_tool_arguments_json_schema("get_recent_alarms", {"device_id": "P-101A", "hours": 999})
    assert not validate_tool_arguments_json_schema("resolve_device", {"query": "进料泵", "extra": 1})


def test_persistent_session_store_survives_restart(tmp_path: Path) -> None:
    db = tmp_path / "sessions.sqlite3"
    op = OperatorContext(operator_id="op_zone_a", role="duty_operator", allowed_zones=["ZONE_A"])
    store1 = SessionStore(ttl_seconds=600, max_sessions=10, discard=lambda _: None, db_path=db)
    with store1.locked(op, "persist-01") as snap:
        snap.active_device_id = "P-101A"
        snap.active_fault_code = "ALM-PMP-101"
        snap.rolling_summary = "已核对 P-101A 振动告警"
        snap.turn_count = 3

    store2 = SessionStore(ttl_seconds=600, max_sessions=10, discard=lambda _: None, db_path=db)
    restored = store2.inspect("persist-01", op)
    assert restored.active_device_id == "P-101A"
    assert restored.active_fault_code == "ALM-PMP-101"
    assert restored.turn_count == 3


def test_mcp_readonly_server_protocol_and_rbac(seeded_repo, tmp_path: Path) -> None:
    tools = ReadonlyToolService(seeded_repo, audit_store=AuditStore(tmp_path / "audit.sqlite3"))
    op = OperatorContext(operator_id="op_zone_a", role="duty_operator", allowed_zones=["ZONE_A"])
    mcp = PetroReadonlyMCPServer(tools, op)

    init_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "petro-alarm-readonly-mcp"

    list_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert names == {"resolve_device", "get_device_status", "get_recent_alarms", "search_sop"}

    ok_resp = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_device_status", "arguments": {"device_id": "P-101A"}},
        }
    )
    assert ok_resp is not None and ok_resp["result"]["isError"] is False
    assert "alarm_count_24h" in ok_resp["result"]["content"][0]["text"]

    deny_resp = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "get_device_status", "arguments": {"device_id": "TK-301"}},
        }
    )
    assert deny_resp is not None and deny_resp["result"]["isError"] is True
    assert "AUTHORIZATION_ERROR" in deny_resp["result"]["content"][0]["text"]
