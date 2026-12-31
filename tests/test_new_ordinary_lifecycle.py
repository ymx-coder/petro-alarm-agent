import asyncio
from contextlib import aclosing
from types import SimpleNamespace

import pytest

from petro_alarm_agent.agent.graph import AlarmTroubleshootingAgent
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import OperatorContext


@pytest.mark.parametrize(
    "failure", [StorageError("fixture storage unavailable"), RuntimeError("fixture worker failed")]
)
def test_consumed_error_terminal_is_not_logged_as_cancelled(failure):
    operator = OperatorContext(operator_id="fixture")
    audit = []

    def invoke(**kwargs):
        raise failure

    stub = SimpleNamespace(
        invoke_turn=invoke,
        _llm=SimpleNamespace(mode="offline"),
        _audit=SimpleNamespace(record=lambda **kw: audit.append(kw["event_type"])),
    )

    async def run():
        cleanup = asyncio.Event()
        events = []
        async with aclosing(
            AlarmTroubleshootingAgent.stream_turn_events(
                stub,
                session_id="fixture",
                user_message="ordinary fixture",
                operator=operator,
                cleanup_done=cleanup,
            )
        ) as gen:
            async for event, data in gen:
                events.append(event)
                if event == "done":
                    assert data["failed"]
                    break
        assert events == ["session_meta", "error", "done"]
        assert cleanup.is_set()
        assert "SSE_STREAM_CANCELLED" not in audit

    asyncio.run(run())


def test_interrupted_ordinary_transaction_restores_committed_snapshot(tmp_path):
    db = tmp_path / "sessions.sqlite"
    operator = OperatorContext(operator_id="fixture")
    store = SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=db)
    with store.locked(operator, "ordinary") as snap:
        snap.active_device_id = "X-101"
    with pytest.raises(KeyboardInterrupt):
        with store.locked(operator, "ordinary") as snap:
            snap.active_device_id = "X-102"
            raise KeyboardInterrupt
    restarted = SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=db)
    assert restarted.inspect("ordinary", operator).active_device_id == "X-101"
    assert store.inspect("ordinary", operator).active_device_id == "X-101"
