"""支持可选 SQLite 持久化的会话状态隔离与 LangGraph 中断线程生命周期管理。"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from petro_alarm_agent.exceptions import StorageError, ValidationError
from petro_alarm_agent.schemas import OperatorContext


@dataclass
class SessionSlotSnapshot:
    """跨轮保留的最小状态。last_tool_payload 只用于复核计量，不传入下一轮。"""

    active_device_id: str | None = None
    active_fault_code: str | None = None
    rolling_summary: str = ""
    recent_messages: list[dict[str, str]] = field(default_factory=list)
    last_tool_payload: dict[str, Any] | None = None
    turn_count: int = 0
    pending_interrupt_thread_id: str | None = None
    interrupted_before_restart: bool = False


@dataclass
class _Entry:
    snapshot: SessionSlotSnapshot = field(default_factory=SessionSlotSnapshot)
    lock: Lock = field(default_factory=Lock)
    last_used: float = field(default_factory=time.monotonic)
    users: int = 0


def _key(operator: OperatorContext, session_id: str) -> tuple[str, str, tuple[str, ...], str]:
    # 调岗、分区变化后不能复用之前的上下文或中断。
    return operator.operator_id, operator.role, tuple(sorted(operator.allowed_zones)), session_id


def _key_str(key: tuple[str, str, tuple[str, ...], str]) -> str:
    return json.dumps([key[0], key[1], list(key[2]), key[3]], ensure_ascii=False)


class SessionStore:
    """同一会话顺序更新，不同会话可以并行；配置 db_path 后槽位与摘要自动持久化至 SQLite。"""

    def __init__(
        self,
        *,
        ttl_seconds: int,
        max_sessions: int,
        discard: Callable[[str], None],
        db_path: Path | None = None,
    ):
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions
        self._discard = discard
        self._db_path = Path(db_path) if db_path is not None else None
        self._entries: dict[tuple[str, str, tuple[str, ...], str], _Entry] = {}
        self._registry_lock = Lock()
        if self._db_path is not None:
            self._init_db()
            self._restore_from_db()

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_snapshots (
                    session_key TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def _restore_from_db(self) -> None:
        assert self._db_path is not None
        cutoff = time.time() - self._ttl
        with closing(sqlite3.connect(self._db_path)) as conn:
            rows = conn.execute(
                "SELECT session_key, payload_json, updated_at FROM session_snapshots WHERE updated_at >= ?",
                (cutoff,),
            ).fetchall()
        for raw_key, raw_payload, updated_at in rows:
            parts = json.loads(raw_key)
            key = (str(parts[0]), str(parts[1]), tuple(parts[2]), str(parts[3]))
            data = json.loads(raw_payload)
            snap = SessionSlotSnapshot(
                active_device_id=data.get("active_device_id"),
                active_fault_code=data.get("active_fault_code"),
                rolling_summary=str(data.get("rolling_summary", "")),
                recent_messages=list(data.get("recent_messages", [])),
                last_tool_payload=None,
                turn_count=int(data.get("turn_count", 0)),
                # MemorySaver 的检查点只在当前进程有效。旧版本保存的线程号不能继续使用。
                interrupted_before_restart=bool(
                    data.get("pending_interrupt_thread_id") or data.get("interrupted_before_restart")
                ),
            )
            elapsed = max(0.0, time.time() - updated_at)
            self._entries[key] = _Entry(snapshot=snap, last_used=time.monotonic() - elapsed)

    def _persist_entry(self, key: tuple[str, str, tuple[str, ...], str], entry: _Entry) -> None:
        if self._db_path is None:
            return
        payload = asdict(entry.snapshot)
        payload["last_tool_payload"] = None
        payload["interrupted_before_restart"] = bool(
            entry.snapshot.pending_interrupt_thread_id or entry.snapshot.interrupted_before_restart
        )
        payload["pending_interrupt_thread_id"] = None
        with closing(sqlite3.connect(self._db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO session_snapshots (session_key, session_id, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (_key_str(key), key[-1], json.dumps(payload, ensure_ascii=False), time.time()),
            )

    def _delete_persisted(self, key: tuple[str, str, tuple[str, ...], str]) -> None:
        if self._db_path is None:
            return
        with closing(sqlite3.connect(self._db_path)) as conn, conn:
            conn.execute("DELETE FROM session_snapshots WHERE session_key = ?", (_key_str(key),))

    def _expire(self) -> None:
        cutoff = time.monotonic() - self._ttl
        expired = [
            key
            for key, entry in self._entries.items()
            if not entry.users and entry.last_used < cutoff
        ]
        for key in expired:
            thread = self._entries.pop(key).snapshot.pending_interrupt_thread_id
            self._delete_persisted(key)
            if thread:
                self._discard(thread)

    @contextmanager
    def locked(self, operator: OperatorContext, session_id: str) -> Iterator[SessionSlotSnapshot]:
        key = _key(operator, session_id)
        with self._registry_lock:
            self._expire()
            if key not in self._entries and len(self._entries) >= self._max_sessions:
                raise StorageError("会话已满，请稍后重试。")
            entry = self._entries.setdefault(key, _Entry())
            entry.users += 1
        try:
            with entry.lock:
                yield entry.snapshot
                entry.last_used = time.monotonic()
                self._persist_entry(key, entry)
        finally:
            with self._registry_lock:
                entry.last_used = time.monotonic()
                entry.users -= 1

    def inspect(self, session_id: str, operator: OperatorContext | None) -> SessionSlotSnapshot:
        """仅供本地评测读快照。同名会话有多个所有者时必须指定操作员。"""
        with self._registry_lock:
            self._expire()
            entries = [
                entry
                for key, entry in self._entries.items()
                if key[-1] == session_id and (operator is None or key == _key(operator, session_id))
            ]
        if len(entries) > 1:
            raise ValidationError("存在同名会话，请指定操作员。")
        if not entries:
            return SessionSlotSnapshot()
        with entries[0].lock:
            return deepcopy(entries[0].snapshot)
