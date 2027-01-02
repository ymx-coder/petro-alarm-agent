"""支持可选 SQLite 持久化的会话状态隔离与 LangGraph 中断线程生命周期管理。"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from dataclasses import replace as _dc_replace
from pathlib import Path
from threading import Lock
from typing import Any

from petro_alarm_agent.agent.alarm_focus import restore_focus
from petro_alarm_agent.agent.memory import filter_recent_messages
from petro_alarm_agent.exceptions import StorageError, ValidationError
from petro_alarm_agent.schemas import FaultCodeSource, OperatorContext

logger = logging.getLogger("petro_alarm_agent.agent.sessions")


class _SessionVersionConflict(StorageError):
    """The ordinary cached snapshot no longer matches the persisted revision."""

# 恢复的槽位会进入 system 槽位头，必须与 security 中的标准格式一致，非法值一律丢弃。
_DEVICE_SLOT_PATTERN = re.compile(r"^[A-Z]{1,6}-\d{2,4}[A-Z]?$")
_FAULT_SLOT_PATTERN = re.compile(
    r"^(?:(?:ALM|ERR|FLT|WRN)-[A-Z]{2,6}-\d{2,4}[A-Z]?|[FW]-\d{3}[A-Z]?)$"
)


def _validated_slot(value: Any, pattern: re.Pattern[str]) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().upper()
    return normalized if pattern.fullmatch(normalized) else None


@dataclass
class SessionSlotSnapshot:
    """跨轮保留的最小状态。last_tool_payload 只用于复核计量，不传入下一轮。"""

    active_device_id: str | None = None
    active_fault_code: str | None = None
    fault_code_source: FaultCodeSource | None = None
    alarm_window_hours: int = 24
    rolling_summary: str = ""
    summary_entries: list[dict[str, Any]] = field(default_factory=list)
    recent_messages: list[dict[str, str]] = field(default_factory=list)
    last_tool_payload: dict[str, Any] | None = None
    turn_count: int = 0
    pending_interrupt_thread_id: str | None = None
    pending_interrupt_operator_id: str | None = None
    interrupted_before_restart: bool = False
    completed_handoff_thread_id: str | None = None
    handoff_audited_thread_id: str | None = None


@dataclass
class _Entry:
    snapshot: SessionSlotSnapshot = field(default_factory=SessionSlotSnapshot)
    lock: Lock = field(default_factory=Lock)
    last_used: float = field(default_factory=time.monotonic)
    users: int = 0
    version: int = 1
    persisted: bool = False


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
        self._last_expire = 0.0
        self._next_expiry = 0.0
        self._registry_lock = Lock()
        if self._db_path is not None:
            self._init_db()
            self._restore_from_db()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
        except BaseException:
            conn.close()
            raise
        return conn

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode = WAL")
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
                WHERE updated_at >= ? AND updated_at <= ? AND length(payload_json) <= 262144
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (cutoff, time.time() + 60, max(1, self._max_sessions) * 2),
            ).fetchall()
            conn.execute(
                "DELETE FROM session_snapshots WHERE updated_at > ?", (time.time() + 60,)
            )

        per_operator_counts: dict[str, int] = {}
        overflow_keys: list[tuple[str, Any]] = []
        corrupt_keys: list[tuple[str, Any]] = []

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
                    tuple(sorted({str(z) for z in parts[2]})),
                    str(parts[3]),
                )
                data = json.loads(raw_payload)
                if not isinstance(data, dict):
                    raise ValueError("payload_json 非对象")
                raw_recent = data.get("recent_messages", [])
                safe_recent = (
                    filter_recent_messages(raw_recent[-40:]) if isinstance(raw_recent, list) else []
                )
                raw_entries = data.get("summary_entries", [])
                safe_entries = (
                    [
                        {
                            str(k)[:64]: (
                                [str(x)[:200] for x in v[:3]]
                                if isinstance(v, list)
                                else str(v)[:1000]
                            )
                            for k, v in e.items()
                        }
                        for e in raw_entries[-3:]
                        if isinstance(e, dict)
                    ]
                    if isinstance(raw_entries, list)
                    else []
                )
                raw_summary = data.get("rolling_summary", "")
                raw_turn_count = data.get("turn_count", 0)
                source, hours = restore_focus(data)
                snap = SessionSlotSnapshot(
                    fault_code_source=source,
                    alarm_window_hours=hours,
                    active_device_id=_validated_slot(
                        data.get("active_device_id"), _DEVICE_SLOT_PATTERN
                    ),
                    active_fault_code=_validated_slot(
                        data.get("active_fault_code"), _FAULT_SLOT_PATTERN
                    ),
                    rolling_summary=raw_summary[:8000] if isinstance(raw_summary, str) else "",
                    summary_entries=safe_entries,
                    recent_messages=safe_recent,
                    last_tool_payload=None,
                    turn_count=(
                        max(0, raw_turn_count)
                        if isinstance(raw_turn_count, int)
                        and not isinstance(raw_turn_count, bool)
                        else 0
                    ),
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
                corrupt_keys.append((str(raw_key), version))
                continue

            op_id = key[0]
            if (
                len(self._entries) >= self._max_sessions
                or per_operator_counts.get(op_id, 0) >= self._max_sessions_per_operator
            ):
                overflow_keys.append((str(raw_key), row_ver))
                continue

            elapsed = max(0.0, time.time() - row_updated)
            self._entries[key] = _Entry(
                snapshot=snap,
                last_used=time.monotonic() - elapsed,
                version=row_ver,
                persisted=True,
            )
            per_operator_counts[op_id] = per_operator_counts.get(op_id, 0) + 1

        if overflow_keys or corrupt_keys:
            try:
                with closing(self._connect()) as conn, conn:
                    for stale_key, stale_version in (*overflow_keys, *corrupt_keys):
                        # 带 version 条件删除，不误删另一实例刚更新的记录。
                        conn.execute(
                            "DELETE FROM session_snapshots "
                            "WHERE session_key = ? AND version = ?",
                            (stale_key, stale_version),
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
        serialized = json.dumps(payload, ensure_ascii=False).encode("utf-8", "replace").decode("utf-8")
        now_ts = time.time()
        key_text = _key_str(key)
        # version/persisted 只在事务提交成功后推进；提交失败时内存状态与库内保持一致，
        # 否则下一次乐观锁会拿着从未落库的版本号去匹配，永远冲突或误判已持久化。
        new_version = entry.version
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
                        raise _SessionVersionConflict("会话状态已被其他实例更新，请重试。")
                    new_version = entry.version + 1
                else:
                    # 新会话不得用 ON CONFLICT 无条件覆盖：库里已有同 key 记录说明
                    # 另一实例已先写入，必须按乐观锁冲突报错，而不是静默吞掉对方状态。
                    try:
                        conn.execute(
                            """
                            INSERT INTO session_snapshots
                                (session_key, session_id, payload_json, updated_at, version)
                            VALUES (?, ?, ?, ?, 1)
                            """,
                            (key_text, key[-1], serialized, now_ts),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise _SessionVersionConflict(
                            "会话状态已被其他实例更新，请重试。"
                        ) from exc
                    new_version = 1
        except StorageError:
            raise
        except sqlite3.Error as exc:
            raise StorageError("会话状态持久化失败，已回滚内存快照。") from exc
        entry.version = new_version
        entry.persisted = True

    @staticmethod
    def _decode_persisted_snapshot(raw_payload: str) -> SessionSlotSnapshot:
        data = json.loads(raw_payload)
        if not isinstance(data, dict):
            raise ValueError("payload_json 非对象")
        raw_recent = data.get("recent_messages", [])
        safe_recent = (
            filter_recent_messages(raw_recent[-40:]) if isinstance(raw_recent, list) else []
        )
        raw_entries = data.get("summary_entries", [])
        safe_entries = (
            [
                {
                    str(k)[:64]: (
                        [str(x)[:200] for x in v[:3]]
                        if isinstance(v, list)
                        else str(v)[:1000]
                    )
                    for k, v in e.items()
                }
                for e in raw_entries[-3:]
                if isinstance(e, dict)
            ]
            if isinstance(raw_entries, list)
            else []
        )
        raw_summary = data.get("rolling_summary", "")
        raw_turn_count = data.get("turn_count", 0)
        source, hours = restore_focus(data)
        return SessionSlotSnapshot(
            fault_code_source=source,
            alarm_window_hours=hours,
            active_device_id=_validated_slot(
                data.get("active_device_id"), _DEVICE_SLOT_PATTERN
            ),
            active_fault_code=_validated_slot(
                data.get("active_fault_code"), _FAULT_SLOT_PATTERN
            ),
            rolling_summary=raw_summary[:8000] if isinstance(raw_summary, str) else "",
            summary_entries=safe_entries,
            recent_messages=safe_recent,
            last_tool_payload=None,
            turn_count=(
                max(0, raw_turn_count)
                if isinstance(raw_turn_count, int)
                and not isinstance(raw_turn_count, bool)
                else 0
            ),
            # MemorySaver 的检查点只在当前进程有效。旧进程保存的线程号不能继续使用。
            pending_interrupt_thread_id=None,
            pending_interrupt_operator_id=None,
            interrupted_before_restart=bool(
                data.get("pending_interrupt_thread_id")
                or data.get("interrupted_before_restart")
            ),
        )

    def _load_persisted_entry(
        self, key: tuple[str, str, tuple[str, ...], str], entry: _Entry
    ) -> None:
        """内存未命中时从 SQLite 加载其他实例已提交的有效会话快照。"""
        if self._db_path is None:
            return
        now = time.time()
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT payload_json, version, updated_at FROM session_snapshots "
                    "WHERE session_key = ? AND updated_at >= ? AND updated_at <= ? "
                    "AND length(payload_json) <= 262144",
                    (_key_str(key), now - self._ttl, now + 60),
                ).fetchone()
        except sqlite3.Error as exc:
            raise StorageError("读取持久化会话状态失败，请稍后重试。") from exc
        if row is None:
            return
        try:
            snap = self._decode_persisted_snapshot(row[0])
            row_ver = max(1, int(row[1] or 1))
            row_updated = float(row[2])
        except Exception as exc:
            logger.warning("忽略损坏的持久化会话记录: %s", exc)
            return
        entry.snapshot = snap
        entry.version = row_ver
        entry.last_used = time.monotonic() - max(0.0, time.time() - row_updated)
        entry.persisted = True

    def _refresh_ordinary_snapshot(
        self, key: tuple[str, str, tuple[str, ...], str], entry: _Entry
    ) -> None:
        """Refresh only an ordinary snapshot with the same persisted session key."""
        if self._db_path is None:
            return
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT payload_json, version, updated_at FROM session_snapshots "
                "WHERE session_key = ? AND updated_at >= ?",
                (_key_str(key), time.time() - self._ttl),
            ).fetchone()
        if row is None:
            return
        data = json.loads(row[0])
        if not isinstance(data, dict) or data.get("interrupted_before_restart") or data.get("pending_interrupt_thread_id"):
            return
        raw_summary = data.get("rolling_summary", "")
        raw_entries = data.get("summary_entries", [])
        raw_recent = data.get("recent_messages", [])
        raw_turn_count = data.get("turn_count", 0)
        source, hours = restore_focus(data)
        snapshot = SessionSlotSnapshot(
            fault_code_source=source,
            alarm_window_hours=hours,
            active_device_id=_validated_slot(data.get("active_device_id"), _DEVICE_SLOT_PATTERN),
            active_fault_code=_validated_slot(data.get("active_fault_code"), _FAULT_SLOT_PATTERN),
            rolling_summary=raw_summary if isinstance(raw_summary, str) else "",
            summary_entries=[dict(e) for e in raw_entries if isinstance(e, dict)]
            if isinstance(raw_entries, list) else [],
            recent_messages=filter_recent_messages(raw_recent) if isinstance(raw_recent, list) else [],
            turn_count=max(0, raw_turn_count)
            if isinstance(raw_turn_count, int) and not isinstance(raw_turn_count, bool) else 0,
        )
        version = max(1, int(row[1]))
        last_used = time.monotonic() - max(0.0, time.time() - float(row[2]))
        entry.snapshot, entry.version, entry.last_used = snapshot, version, last_used
        entry.persisted = True

    def _delete_persisted(
        self, key: tuple[str, str, tuple[str, ...], str], entry: _Entry
    ) -> None:
        # 只删自己版本的那一行：另一实例已更新（version 推进）时不得误删其新状态；
        # 从未落库的条目更不能删同 key 的他人记录。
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
        now_mono = time.monotonic()
        if now_mono < self._next_expiry:
            return
        self._last_expire = now_mono
        cutoff = now_mono - self._ttl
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
        self._next_expiry = (
            min(e.last_used for e in self._entries.values()) + self._ttl
            if self._entries
            else now_mono + 1.0
        )

    @contextmanager
    def locked(self, operator: OperatorContext, session_id: str) -> Iterator[SessionSlotSnapshot]:
        key = _key(operator, session_id)
        with self._registry_lock:
            self._expire()
            if key not in self._entries:
                if len(self._entries) >= self._max_sessions:
                    raise StorageError("会话已满，请稍后重试。")
                op_active = sum(1 for k in self._entries if k[0] == operator.operator_id)
                if op_active >= self._max_sessions_per_operator:
                    raise StorageError("当前操作员活跃会话数已达上限，请复用既有会话或稍后重试。")
                entry = _Entry()
                self._entries[key] = entry
                self._next_expiry = 0.0
            else:
                entry = self._entries[key]
            entry.users += 1

        succeeded = False
        try:
            with entry.lock:
                if self._db_path is not None and not entry.persisted:
                    self._load_persisted_entry(key, entry)
                _s = entry.snapshot
                backup_snapshot = _dc_replace(
                    _s,
                    summary_entries=[dict(e) for e in _s.summary_entries],
                    recent_messages=[dict(m) for m in _s.recent_messages],
                    last_tool_payload=deepcopy(_s.last_tool_payload),
                )
                backup_last_used = entry.last_used
                backup_version = entry.version
                backup_persisted = entry.persisted
                try:
                    yield entry.snapshot
                    entry.last_used = time.monotonic()
                    self._persist_entry(key, entry)
                    succeeded = True
                except BaseException as exc:
                    # 业务失败或 SQLite 持久化异常时原子回滚内存快照与乐观锁状态，
                    # 防止污染状态或拿着未落库的 version/persisted 继续运行。
                    failed_snapshot = entry.snapshot
                    entry.snapshot = backup_snapshot
                    entry.last_used = backup_last_used
                    entry.version = backup_version
                    entry.persisted = backup_persisted
                    # 本轮新登记的人工中断不能随回滚消失：checkpoint 还在，
                    # 丢掉 pending 会让后续普通轮次绕过人工确认。保留登记，
                    # 使审计/持久化失败后仍可通过恢复流程重试。
                    if failed_snapshot.completed_handoff_thread_id:
                        entry.snapshot.completed_handoff_thread_id = (
                            failed_snapshot.completed_handoff_thread_id
                        )
                        entry.snapshot.handoff_audited_thread_id = (
                            failed_snapshot.handoff_audited_thread_id
                        )
                    if (
                        failed_snapshot.pending_interrupt_thread_id
                        and not backup_snapshot.pending_interrupt_thread_id
                    ):
                        entry.snapshot.pending_interrupt_thread_id = (
                            failed_snapshot.pending_interrupt_thread_id
                        )
                        entry.snapshot.pending_interrupt_operator_id = (
                            failed_snapshot.pending_interrupt_operator_id
                        )
                        entry.snapshot.interrupted_before_restart = False
                    # Keep interruption/checkpoint semantics unchanged. Refresh
                    # only ordinary snapshots after a version conflict, so the
                    # next explicit caller retry sees the committed revision.
                    if (
                        isinstance(exc, _SessionVersionConflict)
                        and not backup_snapshot.pending_interrupt_thread_id
                        and not backup_snapshot.interrupted_before_restart
                        and not failed_snapshot.pending_interrupt_thread_id
                        and not failed_snapshot.interrupted_before_restart
                    ):
                        try:
                            self._refresh_ordinary_snapshot(key, entry)
                        except Exception:
                            logger.warning("Could not reload ordinary session revision.")
                    raise
        finally:
            with self._registry_lock:
                if succeeded:
                    entry.last_used = time.monotonic()
                entry.users -= 1
                # 失败且未产出任何有效状态时清理空会话，避免空壳占满容量。
                # 不以 was_new 为条件：首个使用者失败时若还有并发使用者，
                # 清理责任会落到最后一个失败者头上，按 was_new 判断会漏删。
                if (
                    not succeeded
                    and entry.users == 0
                    and not entry.persisted
                    and _is_empty_snapshot(entry.snapshot)
                    and self._entries.get(key) is entry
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
