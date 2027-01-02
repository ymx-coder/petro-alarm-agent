"""操作与权限审计日志持久化仓库（SQLite）。"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_MAX_EVENTS = 200000


def _safe_details(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {"corrupt": True}
    return value if isinstance(value, dict) else {"value": value}


class AuditStore:
    """记录越权拒绝、控制意图中断与只读工具调用的审计日志。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
        except BaseException:
            # A failed or interrupted setup must close the connection.
            conn.close()
            raise
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_events(created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_operator ON audit_events(operator_id, created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_events(event_type, created_at DESC)"
            )
            # The first migration counts existing rows once. Subsequent inserts
            # and deletes maintain the singleton in the same write transaction.
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_order ON audit_events(created_at, event_id)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_retention (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    event_count INTEGER NOT NULL CHECK (event_count >= 0)
                )
            """)
            if conn.execute("SELECT 1 FROM audit_retention WHERE singleton = 1").fetchone() is None:
                conn.execute("INSERT INTO audit_retention SELECT 1, COUNT(*) FROM audit_events")
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS audit_retention_insert AFTER INSERT ON audit_events
                BEGIN
                    UPDATE audit_retention SET event_count = event_count + 1 WHERE singleton = 1;
                END
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS audit_retention_delete AFTER DELETE ON audit_events
                BEGIN
                    UPDATE audit_retention SET event_count = event_count - 1 WHERE singleton = 1;
                END
            """)

    def record(
        self,
        *,
        event_type: str,
        operator_id: str,
        resource_id: str = "",
        session_id: str = "",
        request_id: str = "",
        details: dict[str, Any] | None = None,
    ) -> str:
        now = datetime.now(UTC).isoformat()
        try:
            details_json = json.dumps(
                details or {}, ensure_ascii=False, default=str, allow_nan=False
            )
        except (TypeError, ValueError):
            details_json = json.dumps(
                {"unserializable": True}, ensure_ascii=False, allow_nan=False
            )
        details_json = details_json.encode("utf-8", "replace").decode("utf-8")
        if len(details_json) > 65536:
            original_length = len(details_json)
            preview_limit = 60000
            while True:
                candidate = json.dumps(
                    {
                        "truncated": True,
                        "original_length": original_length,
                        "preview": details_json[:preview_limit],
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                if len(candidate) <= 65536 or preview_limit <= 0:
                    details_json = candidate
                    break
                preview_limit = max(0, preview_limit - (len(candidate) - 65536) - 256)

        def _cap(v: Any, n: int) -> str:
            return str(v).encode("utf-8", "replace").decode("utf-8")[:n]

        last_exc: Exception | None = None
        for _attempt in range(5):
            event_id = f"AUD-{uuid.uuid4().hex.upper()}"
            try:
                with closing(self._connect()) as conn, conn:
                    conn.execute(
                        """
                        INSERT INTO audit_events (
                            event_id, request_id, session_id, operator_id,
                            event_type, resource_id, details_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event_id,
                            _cap(request_id or "internal", 128),
                            _cap(session_id, 128),
                            _cap(operator_id, 128),
                            _cap(event_type, 64),
                            _cap(resource_id, 256),
                            details_json,
                            now,
                        ),
                    )
                    # 保留上限：超出 200k 行时删最旧（批量小删，避免长锁）
                    excess = conn.execute(
                        "SELECT event_count - ? FROM audit_retention WHERE singleton = 1",
                        (_MAX_EVENTS,),
                    ).fetchone()[0]
                    if excess > 0:
                        conn.execute(
                            "DELETE FROM audit_events WHERE event_id IN "
                            "(SELECT event_id FROM audit_events ORDER BY created_at, event_id LIMIT ?)",
                            (excess,),
                        )
                return event_id
            except sqlite3.IntegrityError as exc:
                last_exc = exc
                continue
        assert last_exc is not None
        raise last_exc

    def list_events(
        self,
        *,
        operator_id: str | None = None,
        event_type: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if operator_id:
            clauses.append("operator_id = ?")
            params.append(operator_id)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 200)))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_events {where} ORDER BY created_at DESC, event_id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [
            {
                "event_id": row["event_id"],
                "request_id": row["request_id"],
                "session_id": row["session_id"],
                "operator_id": row["operator_id"],
                "event_type": row["event_type"],
                "resource_id": row["resource_id"],
                "details": _safe_details(row["details_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
