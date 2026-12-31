"""操作与权限审计日志持久化仓库（SQLite）。"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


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
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 5000")
        except BaseException:
            # A failed or interrupted setup must close the connection.
            conn.close()
            raise
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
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
        event_id = f"AUD-{uuid.uuid4().hex[:12].upper()}"
        now = datetime.now(UTC).isoformat()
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
                    request_id or "internal",
                    session_id,
                    operator_id,
                    event_type,
                    resource_id,
                    json.dumps(details or {}, ensure_ascii=False),
                    now,
                ),
            )
        return event_id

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
                "details": json.loads(row["details_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
