"""服务重启只恢复有效的会话上下文，不能伪造已消失的中断检查点。"""

import sqlite3
import time

from petro_alarm_agent.agent.sessions import SessionStore
from petro_alarm_agent.schemas import OperatorContext


def test_restart_keeps_remaining_lifetime_but_drops_dead_threads(tmp_path):
    path = tmp_path / "state.sqlite"
    operator = OperatorContext(operator_id="op_zone_a")

    def store():
        return SessionStore(ttl_seconds=100, max_sessions=20, discard=lambda _: None, db_path=path)

    with store().locked(operator, "case") as state:
        state.active_device_id = "P-101A"
        state.pending_interrupt_thread_id = "in-memory-only"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE session_snapshots SET updated_at = ?", (time.time() - 77,))
    restored = store()
    snapshot = restored.inspect("case", operator)
    assert snapshot.active_device_id == "P-101A"
    assert snapshot.pending_interrupt_thread_id is None
    assert snapshot.interrupted_before_restart
    assert 76 < time.monotonic() - next(iter(restored._entries.values())).last_used < 90
    with restored.locked(operator, "case") as state:
        state.interrupted_before_restart = False
    assert not store().inspect("case", operator).interrupted_before_restart
