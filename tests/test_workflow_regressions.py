"""Ordinary local workflow regressions on synthetic data."""

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace

import pytest

from petro_alarm_agent.agent import memory
from petro_alarm_agent.agent.graph import AlarmTroubleshootingAgent
from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import ChatTurnResponse, OperatorContext


def _operator():
    return OperatorContext(operator_id="fixture")


def _store(path: Path | None = None):
    return SessionStore(ttl_seconds=100, max_sessions=3, discard=lambda _: None, db_path=path)


def _stream(subject, **kwargs):
    return AlarmTroubleshootingAgent.stream_turn_events(
        subject, session_id="sample", user_message="ordinary query", operator=_operator(), **kwargs
    )


@pytest.mark.asyncio
async def test_cancel_while_executor_worker_is_still_queued():
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    worker_release = threading.Event()
    first_started = threading.Event()

    def park_worker():
        first_started.set()
        worker_release.wait(4)

    loop.run_in_executor(None, park_worker)
    try:
        while not first_started.is_set():
            await asyncio.sleep(0)
        finished = threading.Event()
        cleanup = asyncio.Event()

        def invoke(**kwargs):
            finished.set()
            return ChatTurnResponse(session_id="sample", answer="ordinary answer")

        stub = SimpleNamespace(invoke_turn=invoke, _llm=SimpleNamespace(mode="offline"), _audit=None)
        entered = asyncio.Event()

        async def consume():
            async with aclosing(_stream(stub, cleanup_done=cleanup)) as gen:
                await anext(gen)
                entered.set()
                await anext(gen)

        task = asyncio.create_task(consume())
        await entered.wait()
        # Let the worker task submit to the occupied executor.
        await asyncio.sleep(0.02)
        assert not finished.is_set()
        task.cancel()
        await asyncio.sleep(0.02)
        assert not cleanup.is_set()
        worker_release.set()
        done, _ = await asyncio.wait({task}, timeout=1.5)
        if not done:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            pytest.fail("queued worker cancellation never finalized")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set() and cleanup.is_set()
    finally:
        worker_release.set()
        executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_close_at_done_is_not_cancelled_and_request_id_matches():
    recorded = []
    request_ids = []

    def invoke(**kwargs):
        request_ids.append(kwargs["request_id"])
        return ChatTurnResponse(session_id="sample", answer="line\r\nend", model_mode="offline")

    stub = SimpleNamespace(
        _llm=SimpleNamespace(mode="offline"), invoke_turn=invoke,
        _audit=SimpleNamespace(record=lambda **kw: recorded.append(kw)),
    )
    chunks = []
    async with aclosing(_stream(stub)) as gen:
        event, meta = await anext(gen)
        assert event == "session_meta"
        async for event, data in gen:
            if event == "answer_chunk":
                chunks.append(data["text"])
            if event == "done":
                break
    assert "".join(chunks) == "line\r\nend"
    assert meta["request_id"] and request_ids == [meta["request_id"]]
    assert not recorded


def test_concurrent_failed_first_requests_do_not_leave_empty_session():
    s = _store()
    op = _operator()
    inside = threading.Event()
    release = threading.Event()

    def fail(first):
        with pytest.raises(RuntimeError), s.locked(op, "same"):
            if first:
                inside.set()
                assert release.wait(3)
            raise RuntimeError("ordinary failure")

    with ThreadPoolExecutor(max_workers=2) as executor:
        task1 = executor.submit(fail, True)
        assert inside.wait(2)
        task2 = executor.submit(fail, False)
        import time
        deadline = time.monotonic() + 2
        try:
            while next(iter(s._entries.values())).users < 2 and time.monotonic() < deadline:
                time.sleep(0.002)
            assert next(iter(s._entries.values())).users == 2
        finally:
            release.set()
        task1.result(timeout=3)
        task2.result(timeout=3)
    assert not s._entries


def test_two_new_instances_do_not_overwrite_first_committed_snapshot(tmp_path):
    db = tmp_path / "sessions.db"
    a, b = _store(db), _store(db)
    op = _operator()
    with pytest.raises(StorageError), b.locked(op, "same") as snap_b:
        with a.locked(op, "same") as snap_a:
            snap_a.turn_count = 1
        snap_b.turn_count = 7
    assert _store(db).inspect("same", op).turn_count == 1


def test_expiring_old_instance_cannot_delete_newer_committed_snapshot(tmp_path):
    db = tmp_path / "sessions.db"
    a = _store(db)
    op = _operator()
    with a.locked(op, "same") as snap:
        snap.turn_count = 1
    b = _store(db)
    with b.locked(op, "same") as snap:
        snap.turn_count = 2
    a._entries[next(iter(a._entries))].last_used -= 200
    a.inspect("same", op)
    assert _store(db).inspect("same", op).turn_count == 2


def test_failed_transaction_does_not_publish_incremented_version(tmp_path, monkeypatch):
    db = tmp_path / "sessions.db"
    s, op = _store(db), _operator()
    with s.locked(op, "same") as snap:
        snap.turn_count = 1
    entry = next(iter(s._entries.values()))

    class FailCommit:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            raise sqlite3.OperationalError("simulated commit failure")

        def execute(self, *args):
            return SimpleNamespace(rowcount=1)

        def close(self):
            pass

    monkeypatch.setattr(s, "_connect", lambda: FailCommit())
    with pytest.raises(StorageError), s.locked(op, "same") as snap:
        snap.turn_count = 2
    assert entry.version == 1
    assert s.inspect("same", op).turn_count == 1


def test_bounded_answer_and_missing_citations_retained():
    text = ("explanatory sentence. " * 40) + "\n依据：" + ("x" * 500)
    assert len(memory.compact_answer_preserving_citations(text, max_chars=80)) <= 80
    rendered = memory.render_rolling_summary(
        active_device_id=None, active_fault_code=None,
        entries=[{"answer": "source-1", "citations": ["source-1", "source-2"]}],
    )
    assert "source-2" in rendered


def test_missing_tokenizer_does_not_repeat_loading(monkeypatch):
    memory._encoding.cache_clear()
    calls = []

    def unavailable(name):
        calls.append(name)
        raise OSError("missing synthetic tokenizer")

    monkeypatch.setattr(memory.tiktoken, "get_encoding", unavailable)
    monkeypatch.setattr(memory, "_TOKEN_ESTIMATE_FALLBACK_USED", False)
    try:
        assert memory.count_tokens("a simple message") > 0
        assert memory.count_tokens("another message") > 0
        assert calls == ["cl100k_base"]
        assert memory.is_token_estimate_fallback()
    finally:
        memory._encoding.cache_clear()


def test_route_evaluation_uses_current_device_slots_and_separates_fallback():
    from petro_alarm_agent.adapters.llm import ToolDecision
    from petro_alarm_agent.config import Settings
    from petro_alarm_agent.evaluation.ranking import eval_tool_selection_80

    class FixtureModel:
        mode = "openai_compatible:fixture"

        def __init__(self):
            self.contexts = []

        def decide_tool(self, **kwargs):
            self.contexts.append((kwargs["active_device_id"], kwargs["active_fault_code"]))
            # A normal synthetic response generated by the configured fallback.
            return ToolDecision(
                "get_device_status", {"device_id": "P-101B"},
                model_mode="offline_schema_router_fallback",
            )

    model = FixtureModel()
    report = eval_tool_selection_80(
        settings=Settings(_env_file=None),
        llm_client=model,
        cases_data=[{
            "case_id": "ordinary", "user_message": "查询 P-101B 的状态",
            "active_device_id": "P-101A", "active_fault_code": "ALM-PMP-101",
            "expected_tool": "get_device_status",
        }],
    )
    assert model.contexts == [("P-101B", None)] * 3
    assert report["iterations"]["v2_final"]["model_only_total"] == 0
    assert report["iterations"]["v2_final"]["accuracy_pct"] == 100


def test_eval_detects_snapshot_drift_between_full_and_compact():
    from petro_alarm_agent.evaluation.conversations import _full_tool_payload

    compact = {
        "status": {
            "device_id": "D-100", "name": "fixture", "zone": "ZONE_A", "status": "NORMAL",
            "key_metrics": {"temperature": 10}, "last_reported_at": "2026-01-01T00:00:00+00:00",
        },
    }
    unchanged = {"device_id": "D-100", "name": "fixture", "zone": "ZONE_A", "status": "NORMAL",
                 "latest_metrics": {"temperature": 10}, "last_reported_at": "2026-01-01T00:00:00Z"}
    tools = SimpleNamespace(get_device_status=lambda **kwargs: unchanged.copy(), get_recent_alarms=lambda **kwargs: [])
    assert _full_tool_payload(
        tools=tools, operator=_operator(), tool_name="get_device_status",
        device_id="D-100", compact_payload=compact,
    ) == {"status": unchanged, "alarms": []}
    unchanged["latest_metrics"] = {"temperature": 11}
    with pytest.raises(ValueError, match="精简状态已变化"):
        _full_tool_payload(
            tools=tools, operator=_operator(), tool_name="get_device_status",
            device_id="D-100", compact_payload=compact,
        )


def test_prompt_snapshot_contains_exact_validated_bytes(tmp_path):
    import hashlib

    from run_eval import _snapshot_prompts

    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    original = source / "v2_final.json"
    raw = b'{"system_prompt": "fixture", "tools": []}'
    original.write_bytes(raw)
    manifest = _snapshot_prompts(source, target, {"v2_final"})
    original.write_bytes(b'{"system_prompt": "changed", "tools": []}')
    assert (target / original.name).read_bytes() == raw
    assert manifest[original.name] == hashlib.sha256(raw).hexdigest()


def test_report_identifies_token_fallback_and_version_order():
    from petro_alarm_agent.evaluation.report import render_markdown_report

    iterations = {
        name: {"error_count": errors, "accuracy_pct": 50, "model_only_total": 0}
        for name, errors in (("v2_final", 1), ("v0_baseline", 9), ("v1_refined", 4))
    }
    metrics = {
        "evaluated_at_utc": "fixture",
        "reference_utc": "fixture",
        "runtime": {
            "storage_backend": "offline", "llm_mode": "offline_schema_router",
            "embedding_mode": "offline", "prompt_version": "v2_final",
            "token_estimate_mode": "character_fallback_used",
        },
        "multiturn_state_and_tokens": dict.fromkeys((
            "both_retained_count", "total_sessions", "total_turns",
            "avg_input_tokens_compact_tools_full_history", "avg_input_tokens_full_ledger_full_history",
            "avg_input_tokens_optimized", "token_reduction_history_compaction_only_pct",
            "token_reduction_full_optimization_pct",
        ), 1),
        "sop_retrieval_50": {
            "top_k": 3, "vector_only_hits": 1, "hybrid_hits": 1, "total_queries": 1,
            "ranking": {"vector_rank": {"mrr_at_k": 1}, "hybrid_rank": {"mrr_at_k": 1}},
        },
        "tool_selection_regression_80": {
            "iterations": iterations, "total_cases": 1, "total_decisions": 3,
            "fallback_count": 0, "mode_counts": {"offline_schema_router": 3},
            "router_mode": "offline_schema_router",
        },
        "adversarial_security_20": {"overall_pass_count": 0, "total_cases": 0, "breakdown_by_layer": {}},
    }
    text = render_markdown_report(metrics)
    assert "9 → 4 → 1" in text
    assert "字符回退" in text and "N/A" in text


def test_empty_retrieval_eval_has_actionable_error():
    from petro_alarm_agent.evaluation.ranking import eval_sop_retrieval_50

    with pytest.raises(ValueError, match="至少需要"):
        eval_sop_retrieval_50(repo=None, queries_data=[])


@pytest.mark.asyncio
async def test_cancel_cleanup_finishes_when_local_audit_write_fails():
    import asyncio

    def broken_audit(**kw):
        raise OSError("simulated disk error")

    stub = SimpleNamespace(
        _llm=SimpleNamespace(mode="offline"),
        _audit=SimpleNamespace(record=broken_audit),
        invoke_turn=lambda **kw: ChatTurnResponse(
            session_id="sample", answer="ordinary", selected_tool="get_device_status"
        ),
    )
    cleanup = asyncio.Event()
    gen = _stream(stub, cleanup_done=cleanup)
    await anext(gen)
    event, _ = await anext(gen)
    assert event == "tool_result"
    await gen.aclose()
    assert cleanup.is_set()


def test_configure_sqlite_connection_closes_on_setup_error(tmp_path, monkeypatch):
    s = _store(tmp_path / "sessions.db")

    class FailedConnection:
        closed = False

        def execute(self, *args):
            raise sqlite3.OperationalError("simulated pragma error")

        def close(self):
            self.closed = True

    conn = FailedConnection()
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: conn)
    with pytest.raises(sqlite3.OperationalError):
        s._connect()
    assert conn.closed


def test_eval_detects_alarm_snapshot_drift_and_preserves_timestamps():
    from petro_alarm_agent.evaluation.conversations import _full_tool_payload

    row = {
        "alarm_id": "fixture-1", "device_id": "D-100", "fault_code": "fixture",
        "severity": "LOW", "title": "normal sample", "triggered_at": "2026-01-01T00:00:00+00:00",
    }
    full = [dict(row, triggered_at="2026-01-01T00:00:00Z", description="synthetic")]
    tools = SimpleNamespace(get_recent_alarms=lambda **kwargs: full, get_device_status=lambda **kwargs: {"device_id": "D-100"})
    compact = {"hours": 24, "alarms": [row], "total_alarm_count": 1}
    assert _full_tool_payload(
        tools=tools, operator=_operator(), tool_name="get_recent_alarms",
        device_id="D-100", compact_payload=compact,
    )["alarms"] == full
    full[0]["title"] = "updated ordinary sample"
    with pytest.raises(ValueError, match="精简告警已变化"):
        _full_tool_payload(
            tools=tools, operator=_operator(), tool_name="get_recent_alarms",
            device_id="D-100", compact_payload=compact,
        )
