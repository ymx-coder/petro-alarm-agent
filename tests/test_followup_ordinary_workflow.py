import asyncio
import sqlite3
import threading
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from petro_alarm_agent.agent.graph import AlarmTroubleshootingAgent
from petro_alarm_agent.agent import memory
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.schemas import ChatTurnResponse, OperatorContext
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.evaluation.report import render_markdown_report
from petro_alarm_agent.evaluation.conversations import _full_tool_payload


def operator():
    return OperatorContext(operator_id="fixture")


def stream(subject, **kwargs):
    return AlarmTroubleshootingAgent.stream_turn_events(
        subject,
        session_id="fixture",
        user_message="ordinary fixture",
        operator=operator(),
        **kwargs,
    )


def store(path):
    return SessionStore(ttl_seconds=100, max_sessions=10, discard=lambda _: None, db_path=path)


def test_normal_terminal_close_not_cancelled_and_has_request_id():
    async def run():
        audit = []
        requests = []

        def invoke(**kwargs):
            requests.append(kwargs["request_id"])
            return ChatTurnResponse(session_id="fixture", answer="normal\r\nfixture")

        stub = SimpleNamespace(
            invoke_turn=invoke,
            _llm=SimpleNamespace(mode="offline"),
            _audit=SimpleNamespace(record=lambda **kw: audit.append(kw["event_type"])),
        )
        cleanup = asyncio.Event()
        async with aclosing(stream(stub, cleanup_done=cleanup)) as gen:
            _, meta = await anext(gen)
            chunks = []
            async for ev, data in gen:
                if ev == "answer_chunk":
                    chunks.append(data["text"])
                if ev == "done":
                    break
        assert "".join(chunks) == "normal\r\nfixture"
        assert cleanup.is_set()
        assert not audit
        assert meta["request_id"] and requests == [meta["request_id"]]

    asyncio.run(run())


def test_normal_single_running_query_cancel_cleanup():
    async def run():
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def invoke(**kwargs):
            started.set()
            release.wait(2)
            finished.set()
            return ChatTurnResponse(session_id="fixture", answer="ordinary")

        stub = SimpleNamespace(
            invoke_turn=invoke, _llm=SimpleNamespace(mode="offline"), _audit=None
        )
        cleanup = asyncio.Event()

        async def consume():
            async with aclosing(stream(stub, cleanup_done=cleanup)) as gen:
                return [event async for event in gen]

        task = asyncio.create_task(consume())
        try:
            while not started.is_set():
                await asyncio.sleep(0.005)
            task.cancel()
            await asyncio.sleep(0.01)
            assert not cleanup.is_set()
            release.set()
            done, _ = await asyncio.wait({task}, timeout=2)
            assert done
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set() and cleanup.is_set()
        finally:
            release.set()

    asyncio.run(run())


def test_stale_cache_refresh_after_conflict(tmp_path):
    path = tmp_path / "fixture.db"
    op = operator()
    a = store(path)
    with a.locked(op, "fixture") as snap:
        snap.turn_count = 1
    b = store(path)
    with a.locked(op, "fixture") as snap:
        snap.turn_count = 2
    with pytest.raises(StorageError), b.locked(op, "fixture") as snap:
        snap.turn_count += 1
    assert b.inspect("fixture", op).turn_count == 2
    with b.locked(op, "fixture") as snap:
        snap.turn_count += 1
    assert store(path).inspect("fixture", op).turn_count == 3


def test_connection_closed_on_config_failure(tmp_path):
    s = store(tmp_path / "fixture.db")

    class Conn:
        closed = False

        def execute(self, *args):
            raise sqlite3.OperationalError("fixture configuration failure")

        def close(self):
            self.closed = True

    conn = Conn()
    with patch("sqlite3.connect", return_value=conn), pytest.raises(sqlite3.OperationalError):
        s._connect()
    assert conn.closed


def test_tokenizer_failure_cached():
    memory._encoding.cache_clear()
    try:
        with patch.object(
            memory.tiktoken, "get_encoding", side_effect=OSError("fixture cache absent")
        ) as loader:
            assert memory.count_tokens("one normal message") > 0
            assert memory.count_tokens("another normal message") > 0
            assert memory.is_token_estimate_fallback()
            assert loader.call_count == 1
    finally:
        memory._encoding.cache_clear()


def test_eval_matching_snapshot_then_detects_normal_drift():
    status = {
        "device_id": "D-100",
        "name": "fixture",
        "zone": "ZONE_A",
        "status": "NORMAL",
        "latest_metrics": {"sample": 1},
        "last_reported_at": "2026-01-01T00:00:00Z",
    }
    compact = {
        "status": {
            "device_id": "D-100",
            "name": "fixture",
            "zone": "ZONE_A",
            "status": "NORMAL",
            "key_metrics": {"sample": 1},
            "last_reported_at": "2026-01-01T00:00:00+00:00",
            "alarm_count_24h": 0,
        }
    }
    tools = SimpleNamespace(
        get_device_status=lambda **kw: status.copy(), get_recent_alarms=lambda **kw: []
    )
    kwargs = dict(
        tools=tools,
        operator=operator(),
        tool_name="get_device_status",
        device_id="D-100",
        compact_payload=compact,
    )
    assert _full_tool_payload(**kwargs)["status"] == status
    status["latest_metrics"] = {"sample": 2}
    with pytest.raises(ValueError, match="snapshots differ"):
        _full_tool_payload(**kwargs)


def test_report_fixed_order_and_token_estimator():
    iters = {
        name: {"error_count": errors, "accuracy_pct": 50, "model_only_accuracy_pct": None}
        for name, errors in (("v2_final", 1), ("v0_baseline", 9), ("v1_refined", 4))
    }
    metrics = {
        "evaluated_at_utc": "fixture",
        "reference_utc": "fixture",
        "runtime": {
            "storage_backend": "offline",
            "llm_mode": "offline_schema_router",
            "embedding_mode": "offline",
            "prompt_version": "v2_final",
            "token_estimate_mode": "character_fallback_used",
        },
        "multiturn_state_and_tokens": dict.fromkeys(
            (
                "both_retained_count",
                "total_sessions",
                "total_turns",
                "avg_input_tokens_compact_tools_full_history",
                "avg_input_tokens_full_ledger_full_history",
                "avg_input_tokens_optimized",
                "token_reduction_history_compaction_only_pct",
                "token_reduction_full_optimization_pct",
            ),
            1,
        ),
        "sop_retrieval_50": {
            "top_k": 3,
            "vector_only_hits": 1,
            "hybrid_hits": 1,
            "total_queries": 1,
            "ranking": {"vector_rank": {"mrr_at_k": 1}, "hybrid_rank": {"mrr_at_k": 1}},
        },
        "tool_selection_regression_80": {
            "iterations": iters,
            "total_cases": 1,
            "total_decisions": 3,
            "fallback_count": 0,
            "mode_counts": {"offline_schema_router": 3},
            "router_mode": "offline_schema_router",
        },
        "adversarial_security_20": {
            "overall_pass_count": 0,
            "total_cases": 0,
            "breakdown_by_layer": {},
        },
    }
    text = render_markdown_report(metrics)
    assert "9 \u2192 4 \u2192 1" in text and "1 \u2192 9 \u2192 4" not in text
    assert "character fallback" in text and "cl100k_base" not in text
