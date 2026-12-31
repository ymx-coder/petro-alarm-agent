"""支持可选 SQLite 持久化的会话状态隔离与 LangGraph 中断线程生命周期管理。"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from petro_alarm_agent.agent.memory import filter_recent_messages
from petro_alarm_agent.exceptions import StorageError, ValidationError
from petro_alarm_agent.schemas import OperatorContext

logger = logging.getLogger("petro_alarm_agent.agent.sessions")


@dataclass
class SessionSlotSnapshot:
    """跨轮保留的最小状态。last_tool_payload 只用于复核计量，不传入下一轮。"""

    active_device_id: str | None = None
    active_fault_code: str | None = None
    rolling_summary: str = ""
    summary_entries: list[dict[str, Any]] = field(default_factory=list)
    recent_messages: list[dict[str, str]] = field(default_factory=list)
    last_tool_payload: dict[str, Any] | None = None
    turn_count: int = 0
    pending_interrupt_thread_id: str | None = None
    pending_interrupt_operator_id: str | None = None
    interrupted_before_restart: bool = False


@dataclass
class _Entry:
    snapshot: SessionSlotSnapshot = field(default_factory=SessionSlotSnapshot)
    lock: Lock = field(default_factory=Lock)
    last_used: float = field(default_factory=time.monotonic)
    users: int = 0
    version: int = 1
    persisted: bool = False
    completed: bool = False


def _key(operator: OperatorContext, session_id: str) -> tuple[str, str, tuple[str, ...], str]:
    # 调岗、分区变化后不能复用之前的上下文或中断。
    return operator.operator_id, operator.role, tuple(sorted(operator.allowed_zones)), session_id


def _key_str(key: tuple[str, str, tuple[str, ...], str]) -> str:
    return json.dumps([key[0], key[1], list(key[2]), key[3]], ensure_ascii=False)


def _is_empty_snapshot(snap: SessionSlotSnapshot) -> bool:
    return (
        snap.turn_count == 0
        and snap.active_device_id is None
        and snap.active_fault_code is None
        and not snap.rolling_summary
        and not snap.summary_entries
        and not snap.recent_messages
        and snap.pending_interrupt_thread_id is None
        and not snap.interrupted_before_restart
    )


class SessionStore:
    """同一会话顺序更新，不同会话可以并行；配置 db_path 后槽位与摘要自动持久化至 SQLite。"""

    def __init__(
        self,
        *,
        ttl_seconds: int,
        max_sessions: int,
        discard: Callable[[str], None],
        db_path: Path | None = None,
        max_sessions_per_operator: int | None = None,
    ):
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions
        self._max_sessions_per_operator = (
            min(max_sessions, max_sessions_per_operator)
            if max_sessions_per_operator is not None
            else max_sessions
        )
        self._discard = discard
        self._db_path = Path(db_path) if db_path is not None else None
        self._entries: dict[tuple[str, str, tuple[str, ...], str], _Entry] = {}
        self._registry_lock = Lock()
        if self._db_path is not None:
            self._init_db()
            self._restore_from_db()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 5000")
        except BaseException:
            conn.close()
            raise
        return conn

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_snapshots (
                    session_key TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(session_snapshots)").fetchall()
            }
            if "version" not in cols:
                conn.execute(
                    "ALTER TABLE session_snapshots ADD COLUMN version INTEGER NOT NULL DEFAULT 1"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_updated ON session_snapshots(updated_at DESC)"
            )

    def _restore_from_db(self) -> None:
        assert self._db_path is not None
        cutoff = time.time() - self._ttl
        with closing(self._connect()) as conn, conn:
            # 启动恢复前先清理已过期的 SQLite 记录
            conn.execute("DELETE FROM session_snapshots WHERE updated_at < ?", (cutoff,))
            rows = conn.execute(
                """
                SELECT session_key, payload_json, updated_at, version
                FROM session_snapshots
                WHERE updated_at >= ?
                ORDER BY updated_at DESC
                """,
                (cutoff,),
            ).fetchall()

        per_operator_counts: dict[str, int] = {}
        overflow_keys: list[str] = []
        corrupt_keys: list[str] = []

        for raw_key, raw_payload, updated_at, version in rows:
            try:
                parts = json.loads(raw_key)
                if (
                    not isinstance(parts, list)
                    or len(parts) != 4
                    or not isinstance(parts[2], list)
                ):
                    raise ValueError("session_key 结构非法")
                key = (
                    str(parts[0]),
                    str(parts[1]),
                    tuple(str(z) for z in parts[2]),
                    str(parts[3]),
                )
                data = json.loads(raw_payload)
                if not isinstance(data, dict):
                    raise ValueError("payload_json 非对象")
                raw_recent = data.get("recent_messages", [])
                safe_recent = (
                    filter_recent_messages(raw_recent) if isinstance(raw_recent, list) else []
                )
                raw_entries = data.get("summary_entries", [])
                safe_entries = (
                    [dict(e) for e in raw_entries if isinstance(e, dict)]
                    if isinstance(raw_entries, list)
                    else []
                )
                snap = SessionSlotSnapshot(
                    active_device_id=data.get("active_device_id"),
                    active_fault_code=data.get("active_fault_code"),
                    rolling_summary=str(data.get("rolling_summary", "")),
                    summary_entries=safe_entries,
                    recent_messages=safe_recent,
                    last_tool_payload=None,
                    turn_count=max(0, int(data.get("turn_count", 0))),
                    # MemorySaver 的检查点只在当前进程有效。旧进程保存的线程号不能继续使用。
                    pending_interrupt_thread_id=None,
                    pending_interrupt_operator_id=None,
                    interrupted_before_restart=bool(
                        data.get("pending_interrupt_thread_id")
                        or data.get("interrupted_before_restart")
                    ),
                )
                row_updated = float(updated_at)
                row_ver = max(1, int(version or 1))
            except Exception as exc:
                logger.warning("忽略并隔离损坏的持久化会话记录: %s", exc)
                corrupt_keys.append(str(raw_key))
                continue

            op_id = key[0]
            if (
                len(self._entries) >= self._max_sessions
                or per_operator_counts.get(op_id, 0) >= self._max_sessions_per_operator
            ):
                overflow_keys.append(str(raw_key))
                continue

            elapsed = max(0.0, time.time() - row_updated)
            self._entries[key] = _Entry(
                snapshot=snap,
                last_used=time.monotonic() - elapsed,
                version=row_ver,
                persisted=True,
                completed=True,
            )
            per_operator_counts[op_id] = per_operator_counts.get(op_id, 0) + 1

        if overflow_keys or corrupt_keys:
            try:
                with closing(self._connect()) as conn, conn:
                    for stale_key in (*overflow_keys, *corrupt_keys):
                        conn.execute(
                            "DELETE FROM session_snapshots WHERE session_key = ?", (stale_key,)
                        )
            except sqlite3.Error as exc:
                logger.warning("清理超限或损坏会话记录失败: %s", exc)

    def _persist_entry(self, key: tuple[str, str, tuple[str, ...], str], entry: _Entry) -> None:
        if self._db_path is None:
            return
        payload = asdict(entry.snapshot)
        payload["last_tool_payload"] = None
        payload["recent_messages"] = filter_recent_messages(entry.snapshot.recent_messages)
        payload["interrupted_before_restart"] = bool(
            entry.snapshot.pending_interrupt_thread_id or entry.snapshot.interrupted_before_restart
        )
        payload["pending_interrupt_thread_id"] = None
        payload["pending_interrupt_operator_id"] = None
        serialized = json.dumps(payload, ensure_ascii=False)
        now_ts = time.time()
        key_text = _key_str(key)
        try:
            with closing(self._connect()) as conn, conn:
                if entry.persisted:
                    cur = conn.execute(
                        """
                        UPDATE session_snapshots
                        SET payload_json = ?, updated_at = ?, version = version + 1
                        WHERE session_key = ? AND version = ?
                        """,
                        (serialized, now_ts, key_text, entry.version),
                    )
                    if cur.rowcount == 0:
                        raise StorageError("会话状态已被其他实例更新，请重试。")
                    next_version = entry.version + 1
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO session_snapshots (session_key, session_id, payload_json, updated_at, version)
                        VALUES (?, ?, ?, ?, 1)
                        ON CONFLICT(session_key) DO NOTHING
                        """,
                        (key_text, key[-1], serialized, now_ts),
                    )
                    if cur.rowcount == 0:
                        raise StorageError("会话状态已被其他实例更新，请重试。")
                    next_version = 1
            # The connection context has committed successfully. Publish the
            # version only after that boundary so a failed commit can be retried.
            entry.version = next_version
            entry.persisted = True
        except StorageError:
            raise
        except sqlite3.Error as exc:
            raise StorageError("会话状态持久化失败，已回滚内存快照。") from exc

    def _delete_persisted(
        self, key: tuple[str, str, tuple[str, ...], str], entry: _Entry
    ) -> None:
        if self._db_path is None or not entry.persisted:
            return
        try:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    "DELETE FROM session_snapshots WHERE session_key = ? AND version = ?",
                    (_key_str(key), entry.version),
                )
        except sqlite3.Error as exc:
            logger.warning("删除过期持久化会话失败: %s", exc)

    def _expire(self) -> None:
        cutoff = time.monotonic() - self._ttl
        expired = [
            key
            for key, entry in self._entries.items()
            if not entry.users and entry.last_used < cutoff
        ]
        for key in expired:
            entry = self._entries.pop(key)
            thread = entry.snapshot.pending_interrupt_thread_id
            self._delete_persisted(key, entry)
            if thread:
                self._discard(thread)

    @contextmanager
    def locked(self, operator: OperatorContext, session_id: str) -> Iterator[SessionSlotSnapshot]:
        key = _key(operator, session_id)
        with self._registry_lock:
            self._expire()
            was_new = key not in self._entries
            if was_new:
                if len(self._entries) >= self._max_sessions:
                    raise StorageError("会话已满，请稍后重试。")
                op_active = sum(1 for k in self._entries if k[0] == operator.operator_id)
                if op_active >= self._max_sessions_per_operator:
                    raise StorageError("当前操作员活跃会话数已达上限，请复用既有会话或稍后重试。")
                entry = _Entry()
                self._entries[key] = entry
            else:
                entry = self._entries[key]
            entry.users += 1

        succeeded = False
        try:
            with entry.lock:
                backup_snapshot = deepcopy(entry.snapshot)
                backup_last_used = entry.last_used
                try:
                    yield entry.snapshot
                    entry.last_used = time.monotonic()
                    self._persist_entry(key, entry)
                    succeeded = True
                    entry.completed = True
                except Exception:
                    # 业务失败或 SQLite 持久化异常时原子回滚内存快照，防止污染状态
                    entry.snapshot = backup_snapshot
                    entry.last_used = backup_last_used
                    raise
        finally:
            with self._registry_lock:
                if succeeded:
                    entry.last_used = time.monotonic()
                entry.users -= 1
                # 首轮失败且未产出任何有效状态时清理空会话，避免空壳占满容量
                if (
                    not succeeded
                    and not entry.completed
                    and entry.users == 0
                    and _is_empty_snapshot(entry.snapshot)
                ):
                    self._entries.pop(key, None)

    def inspect(self, session_id: str, operator: OperatorContext | None) -> SessionSlotSnapshot:
        """仅供本地评测读快照；必须指定操作员上下文，杜绝跨操作员越权读取并防过期竞态。"""
        if operator is None:
            raise ValidationError("查询会话快照必须指定操作员上下文。")
        key = _key(operator, session_id)
        with self._registry_lock:
            self._expire()
            entry = self._entries.get(key)
            if entry is None:
                return SessionSlotSnapshot()
            # 持有引用计数，防止释放注册表锁后并发过期清理引发竞态
            entry.users += 1
        try:
            with entry.lock:
                return deepcopy(entry.snapshot)
        finally:
            with self._registry_lock:
                entry.users -= 1
