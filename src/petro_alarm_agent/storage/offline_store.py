"""离线 SQLite + 内存向量后端：用三元组近似设备消歧，用余弦相似度检索规程。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from petro_alarm_agent.adapters.embeddings import EmbeddingClient
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import (
    AlarmRecord,
    DeviceCandidate,
    DeviceRecord,
    SOPDocument,
    SOPSearchHit,
)
from petro_alarm_agent.security import extract_fault_codes
from petro_alarm_agent.storage.base import PetroRepository, pg_trgm_similarity
from petro_alarm_agent.storage.sop_index import SOPIndex


def _normalize_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


class OfflineSQLiteRepository(PetroRepository):
    """基于本地 SQLite 的离线实现，支持三元组模糊匹配与余弦向量检索。"""

    backend_name = "offline_sqlite"

    def __init__(self, db_path: Path, embedding_client: EmbeddingClient) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._index = SOPIndex(embedding_client)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 5000")
        except BaseException:
            conn.close()
            raise
        return conn

    @staticmethod
    def _tables_empty(conn: sqlite3.Connection) -> bool:
        return not any(
            conn.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone()
            for name in ("devices", "device_aliases", "alarms", "sop_documents")
        )

    def is_empty(self) -> bool:
        with closing(self._connect()) as conn:
            return self._tables_empty(conn)

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    short_name TEXT NOT NULL,
                    device_type TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    location TEXT NOT NULL,
                    explosion_proof_grade TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latest_metrics TEXT NOT NULL,
                    full_ledger_metadata TEXT NOT NULL,
                    last_reported_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS device_aliases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
                    alias TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alias_device ON device_aliases(device_id);
                CREATE TABLE IF NOT EXISTS alarms (
                    alarm_id TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
                    zone TEXT NOT NULL,
                    fault_code TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    sensor_payload TEXT NOT NULL,
                    triggered_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alarm_dev_time ON alarms(device_id, triggered_at DESC);
                CREATE TABLE IF NOT EXISTS sop_documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    device_type TEXT NOT NULL,
                    fault_codes TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citation TEXT NOT NULL,
                    embedding TEXT NOT NULL
                );
                """
            )

    def seed_data(
        self,
        *,
        devices: list[DeviceRecord],
        alarms: list[AlarmRecord],
        sops: list[SOPDocument],
    ) -> None:
        if not self.is_empty():
            return
        # 旧版 SQLite 表可能没有外键声明；在初始导入时仍执行一致的关联校验。
        device_ids = {dev.device_id.strip().upper() for dev in devices}
        if any(alarm.device_id.strip().upper() not in device_ids for alarm in alarms):
            raise StorageError("样例告警包含未在设备台账中登记的位号。")
        # 两种后端采用同一语料次序，避免随机 SVD 在行置换后出现不同的近邻排序。
        sops = sorted(sops, key=lambda doc: doc.doc_id)
        sop_vectors = self._index.embed_documents(sops)

        with closing(self._connect()) as conn, conn:
            # 向量生成可能较慢。取得写锁后再检查，防止并行启动覆盖其他进程写入的台账。
            conn.execute("BEGIN IMMEDIATE")
            if not self._tables_empty(conn):
                return

            for dev in devices:
                dev_id = dev.device_id.strip().upper()
                conn.execute(
                    """
                    INSERT INTO devices (
                        device_id, name, short_name, device_type, zone, location,
                        explosion_proof_grade, status, latest_metrics,
                        full_ledger_metadata, last_reported_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dev_id,
                        dev.name,
                        dev.short_name,
                        dev.device_type.strip().lower(),
                        dev.zone.strip().upper(),
                        dev.location,
                        dev.explosion_proof_grade,
                        dev.status,
                        json.dumps(dev.latest_metrics, ensure_ascii=False),
                        json.dumps(dev.full_ledger_metadata, ensure_ascii=False),
                        _normalize_utc(dev.last_reported_at).isoformat(),
                    ),
                )
                for alias in dev.aliases:
                    conn.execute(
                        "INSERT INTO device_aliases (device_id, alias) VALUES (?, ?)",
                        (dev_id, alias),
                    )

            for alarm in alarms:
                conn.execute(
                    """
                    INSERT INTO alarms (
                        alarm_id, device_id, zone, fault_code, severity,
                        title, description, sensor_payload, triggered_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alarm.alarm_id,
                        alarm.device_id.strip().upper(),
                        alarm.zone.strip().upper(),
                        alarm.fault_code.strip().upper(),
                        alarm.severity,
                        alarm.title,
                        alarm.description,
                        json.dumps(alarm.sensor_payload, ensure_ascii=False),
                        _normalize_utc(alarm.triggered_at).isoformat(),
                    ),
                )

            for doc, vec in zip(sops, sop_vectors, strict=True):
                conn.execute(
                    """
                    INSERT INTO sop_documents (
                        doc_id, title, section, device_type, fault_codes,
                        keywords, content, citation, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.doc_id,
                        doc.title,
                        doc.section,
                        doc.device_type.strip().lower(),
                        json.dumps(
                            [c.strip().upper() for c in doc.fault_codes], ensure_ascii=False
                        ),
                        json.dumps(doc.keywords, ensure_ascii=False),
                        doc.content,
                        doc.citation,
                        json.dumps([round(float(x), 6) for x in vec.tolist()]),
                    ),
                )

    def resolve_devices(
        self,
        query: str,
        *,
        allowed_zones: list[str],
        limit: int = 5,
    ) -> list[DeviceCandidate]:
        if not allowed_zones:
            return []
        q_clean = query.strip().lower()
        normalized_zones = [z.strip().upper() for z in allowed_zones]
        placeholders = ",".join("?" for _ in normalized_zones)
        with closing(self._connect()) as conn:
            dev_rows = conn.execute(
                f"SELECT * FROM devices WHERE UPPER(zone) IN ({placeholders})",
                tuple(normalized_zones),
            ).fetchall()
            alias_rows = conn.execute("SELECT device_id, alias FROM device_aliases").fetchall()

        alias_map: dict[str, list[str]] = {}
        for row in alias_rows:
            alias_map.setdefault(str(row["device_id"]).strip().upper(), []).append(row["alias"])

        candidates: list[DeviceCandidate] = []
        for row in dev_rows:
            device_id = str(row["device_id"]).strip().upper()
            aliases = alias_map.get(device_id, [])

            # 近似 PostgreSQL pg_trgm 算法：设备号精确命中或别名/名称/简称三元组 Jaccard 相似度最大值
            best_score = 0.0
            matched_by = "pg_trgm"
            if q_clean == device_id.lower():
                best_score = 1.0
                matched_by = "exact_device_id"
            else:
                for alias in aliases:
                    sim = pg_trgm_similarity(q_clean, alias.lower())
                    if sim > best_score:
                        best_score = sim
                        matched_by = f"alias_trgm:{alias}"

                for field_name in ("short_name", "name", "device_id"):
                    sim = pg_trgm_similarity(q_clean, str(row[field_name]).lower())
                    if sim > best_score:
                        best_score = sim
                        matched_by = f"{field_name}_trgm"

            if best_score >= 0.15:
                candidates.append(
                    DeviceCandidate(
                        device_id=device_id,
                        name=row["name"],
                        short_name=row["short_name"],
                        zone=str(row["zone"]).strip().upper(),
                        location=row["location"],
                        status=row["status"],
                        similarity=round(min(best_score, 1.0), 4),
                        matched_by=matched_by,
                    )
                )

        candidates.sort(key=lambda item: (-item.similarity, item.device_id))
        return candidates[:limit]

    def get_device(self, device_id: str) -> DeviceRecord | None:
        normalized_id = device_id.strip().upper()
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM devices WHERE UPPER(device_id) = ?",
                (normalized_id,),
            ).fetchone()
            if not row:
                return None
            aliases = [
                r["alias"]
                for r in conn.execute(
                    "SELECT alias FROM device_aliases WHERE UPPER(device_id) = ?",
                    (normalized_id,),
                ).fetchall()
            ]
        return DeviceRecord(
            device_id=row["device_id"],
            name=row["name"],
            short_name=row["short_name"],
            device_type=row["device_type"],
            zone=row["zone"],
            location=row["location"],
            explosion_proof_grade=row["explosion_proof_grade"],
            status=row["status"],
            latest_metrics=json.loads(row["latest_metrics"]),
            full_ledger_metadata=json.loads(row["full_ledger_metadata"]),
            aliases=aliases,
            last_reported_at=_normalize_utc(datetime.fromisoformat(row["last_reported_at"])),
        )

    def get_recent_alarms(
        self,
        device_id: str,
        *,
        hours: int = 24,
        reference_time: datetime | None = None,
    ) -> list[AlarmRecord]:
        normalized_id = device_id.strip().upper()
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM alarms WHERE UPPER(device_id) = ? ORDER BY triggered_at DESC, alarm_id ASC",
                (normalized_id,),
            ).fetchall()
        if not rows:
            return []
        ref = _normalize_utc(reference_time) if reference_time is not None else datetime.now(UTC)
        cutoff = ref - timedelta(hours=hours)
        results: list[AlarmRecord] = []
        for row in rows:
            ts = _normalize_utc(datetime.fromisoformat(row["triggered_at"]))
            if cutoff <= ts <= ref:
                results.append(
                    AlarmRecord(
                        alarm_id=row["alarm_id"],
                        device_id=row["device_id"],
                        zone=row["zone"],
                        fault_code=row["fault_code"],
                        severity=row["severity"],
                        title=row["title"],
                        description=row["description"],
                        sensor_payload=json.loads(row["sensor_payload"]),
                        triggered_at=ts,
                    )
                )
        return sorted(results, key=lambda alarm: (-alarm.triggered_at.timestamp(), alarm.alarm_id))

    def _load_sops(self) -> tuple[list[SOPDocument], list[list[float]]]:
        # SQLite 样例按写入顺序拟合 LSA，重启后需保持相同的文档次序，并拉取全量向量做完整性校验。
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM sop_documents ORDER BY rowid").fetchall()
        docs = [
            SOPDocument.model_validate(
                {
                    **dict(row),
                    "fault_codes": json.loads(row["fault_codes"]),
                    "keywords": json.loads(row["keywords"]),
                }
            )
            for row in rows
        ]
        vectors = [json.loads(row["embedding"]) for row in rows]
        return docs, vectors

    def search_sops(
        self,
        query: str,
        *,
        fault_code: str | None = None,
        device_type: str | None = None,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> list[SOPSearchHit]:
        query_vec = self._index.query(query, self._load_sops)
        if query_vec is None:
            return []
        clean_type = device_type.strip().lower() if device_type and device_type.strip() else None
        with closing(self._connect()) as conn:
            if clean_type:
                rows = conn.execute(
                    "SELECT * FROM sop_documents WHERE LOWER(device_type) = ?",
                    (clean_type,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM sop_documents").fetchall()

        extracted_codes = set(extract_fault_codes(query))
        if fault_code and fault_code.strip():
            extracted_codes.add(fault_code.strip().upper())

        hits: list[SOPSearchHit] = []
        for row in rows:
            doc_vec = np.asarray(json.loads(row["embedding"]), dtype=np.float32)
            if doc_vec.shape != query_vec.shape or not np.isfinite(doc_vec).all():
                raise StorageError(f"规程 {row['doc_id']} 的向量维度或数值非法。")
            vector_score = float(np.dot(query_vec, doc_vec))
            if not np.isfinite(vector_score):
                vector_score = 0.0
            doc_codes = [str(c).strip().upper() for c in json.loads(row["fault_codes"])]
            exact_hit = bool(extracted_codes.intersection(doc_codes))

            exact_flag = mode == "hybrid" and exact_hit
            # 先按故障码命中分组，再按余弦相似度排序，不给关键词重复加分。
            final_score = vector_score + (2.0 if exact_flag else 0.0)

            content = str(row["content"])
            excerpt = content[:180] + ("..." if len(content) > 180 else "")
            hits.append(
                SOPSearchHit(
                    doc_id=row["doc_id"],
                    title=row["title"],
                    section=row["section"],
                    fault_codes=doc_codes,
                    excerpt=excerpt,
                    citation=row["citation"],
                    score=round(final_score, 4),
                    exact_code_match=exact_flag,
                    vector_score=round(vector_score, 4),
                )
            )

        hits.sort(key=lambda item: (not item.exact_code_match, -item.vector_score, item.doc_id))
        return hits[:top_k]
