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
from petro_alarm_agent.storage.base import (
    PetroRepository,
    pg_trgm_similarity,
    validate_hours,
    validate_resolve_limit,
    validate_search_mode,
    validate_top_k,
)
from petro_alarm_agent.storage.sop_index import SOPIndex


def _normalize_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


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
            # A failed or interrupted setup must close the connection.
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

    def needs_seed(self) -> bool:
        with closing(self._connect()) as conn:
            return any(
                not conn.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone()
                for name in ("devices", "alarms", "sop_documents")
            )

    def ping(self) -> bool:
        """readyz 连通性真查（99）：库文件须存在且核心表齐全，只 SELECT 1 不算。

        文件被删后 sqlite3.connect 会悄悄建空库，故先查 is_file；
        表缺失（空库/半成品）同样判不就绪。
        """
        if not self.db_path.is_file():
            return False
        try:
            with closing(sqlite3.connect(self.db_path, timeout=2.0)) as conn:
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name IN ('devices', 'device_aliases', 'alarms', 'sop_documents')"
                ).fetchall()
            return len(rows) == 4
        except sqlite3.Error:
            return False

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
        self._migrate_legacy_foreign_keys()

    _FK_TABLE_DDL = {
        "device_aliases": """
            CREATE TABLE device_aliases_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
                alias TEXT NOT NULL
            )
        """,
        "alarms": """
            CREATE TABLE alarms_new (
                alarm_id TEXT PRIMARY KEY,
                device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
                zone TEXT NOT NULL,
                fault_code TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                sensor_payload TEXT NOT NULL,
                triggered_at TEXT NOT NULL
            )
        """,
    }
    _FK_TABLE_COLUMNS = {
        "device_aliases": "id, device_id, alias",
        "alarms": (
            "alarm_id, device_id, zone, fault_code, severity, title, "
            "description, sensor_payload, triggered_at"
        ),
    }

    def _migrate_legacy_foreign_keys(self) -> None:
        """旧库表若建于无 FK 时代，CREATE IF NOT EXISTS 永不补 FK（57）。

        检测 foreign_key_list，缺失则在单事务内重建表并原样搬数据；存在孤儿行
        时 foreign_key_check 失败并整体回滚、抛 StorageError，绝不静默丢数据。
        """
        conn = self._connect()
        try:
            missing = [
                table
                for table in self._FK_TABLE_DDL
                if not any(
                    row[2] == "devices"
                    for row in conn.execute(f"PRAGMA foreign_key_list({table})")
                )
            ]
            if not missing:
                return
            conn.isolation_level = None
            conn.execute("PRAGMA foreign_keys = OFF")
            try:
                conn.execute("BEGIN IMMEDIATE")
                for table in missing:
                    columns = self._FK_TABLE_COLUMNS[table]
                    conn.execute(self._FK_TABLE_DDL[table])
                    conn.execute(
                        f"INSERT INTO {table}_new ({columns}) SELECT {columns} FROM {table}"
                    )
                    conn.execute(f"DROP TABLE {table}")
                    conn.execute(f"ALTER TABLE {table}_new RENAME TO {table}")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alias_device ON device_aliases(device_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alarm_dev_time "
                    "ON alarms(device_id, triggered_at DESC)"
                )
                violations = conn.execute("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise StorageError(
                        "旧库存在无对应设备的孤儿别名/告警记录，FK 迁移已回滚，"
                        "请先人工清理孤儿数据。"
                    )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.execute("PRAGMA foreign_keys = ON")
        except StorageError:
            raise
        except sqlite3.Error as exc:
            raise StorageError("旧库外键迁移失败，请核查数据库文件。") from exc
        finally:
            conn.close()

    def seed_data(
        self,
        *,
        devices: list[DeviceRecord],
        alarms: list[AlarmRecord],
        sops: list[SOPDocument],
    ) -> None:
        try:
            self._seed_data(devices=devices, alarms=alarms, sops=sops)
        except StorageError:
            raise
        except Exception as exc:
            # 种子写入的原始 sqlite/向量异常统一成 StorageError（67），不向调用方泄漏裸异常。
            raise StorageError("离线样例数据写入失败，请核查数据库与向量配置。") from exc

    def _seed_data(
        self,
        *,
        devices: list[DeviceRecord],
        alarms: list[AlarmRecord],
        sops: list[SOPDocument],
    ) -> None:
        if not self.needs_seed():
            return
        device_ids = {device.device_id.strip().upper() for device in devices}
        if any(alarm.device_id.strip().upper() not in device_ids for alarm in alarms):
            raise StorageError("告警样例包含未在设备台账中登记的设备。")
        # 两种后端采用同一语料次序，避免随机 SVD 在行置换后出现不同的近邻排序。
        sops = sorted(sops, key=lambda doc: doc.doc_id)
        sop_vectors = self._index.embed_documents(sops)

        with closing(self._connect()) as conn, conn:
            # 向量生成可能较慢。取得写锁后再检查，防止并行启动覆盖其他进程写入的台账。
            conn.execute("BEGIN IMMEDIATE")
            empty = {
                name: not conn.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone()
                for name in ("devices", "alarms", "sop_documents")
            }
            if not any(empty.values()):
                return

            for dev in devices if empty["devices"] else []:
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

            for alarm in alarms if empty["alarms"] else []:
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

            for doc, vec in zip(sops, sop_vectors, strict=True) if empty["sop_documents"] else []:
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
        validate_resolve_limit(limit)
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
            alias_rows = conn.execute(
                f"SELECT a.device_id, a.alias FROM device_aliases a "
                f"JOIN devices d ON UPPER(d.device_id)=UPPER(a.device_id) "
                f"WHERE UPPER(d.zone) IN ({placeholders})",
                tuple(normalized_zones),
            ).fetchall()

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
        validate_hours(hours)
        normalized_id = device_id.strip().upper()
        ref = _normalize_utc(reference_time) if reference_time is not None else datetime.now(UTC)
        cutoff = ref - timedelta(hours=hours)
        # SQL 粗筛窗口左右各放宽 14 小时，覆盖全时区偏移与 Z/+00:00 字典序差异，
        # 再由 Python 按真实 UTC 时间戳精确过滤 cutoff <= ts <= ref。
        sql_cutoff = (cutoff - timedelta(hours=14)).isoformat()
        sql_ref = (ref + timedelta(hours=14)).isoformat()
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM alarms WHERE UPPER(device_id) = ? "
                "AND triggered_at >= ? AND triggered_at <= ? "
                "ORDER BY triggered_at DESC, alarm_id ASC LIMIT 5000",
                (normalized_id, sql_cutoff, sql_ref),
            ).fetchall()
        results: list[AlarmRecord] = []
        for row in rows:
            try:
                ts = _normalize_utc(datetime.fromisoformat(row["triggered_at"]))
                payload = json.loads(row["sensor_payload"])
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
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
                        sensor_payload=payload,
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
        validate_top_k(top_k)
        validate_search_mode(mode)
        clean_type = device_type.strip().lower() if device_type and device_type.strip() else None
        # 只校验过滤集向量（69）：其他设备类型的坏向量不阻断本次检索。
        snap = self._index.query_snapshot(
            query,
            self._load_sops,
            include=(lambda doc: doc.device_type.strip().lower() == clean_type)
            if clean_type
            else None,
        )
        if snap is None:
            return []
        query_vec, snap_docs, snap_vecs = snap
        rows = [
            {
                "doc_id": doc.doc_id, "title": doc.title, "section": doc.section,
                "device_type": doc.device_type, "fault_codes": json.dumps(doc.fault_codes),
                "content": doc.content, "citation": doc.citation,
                "embedding": json.dumps(vec),
            }
            for doc, vec in zip(snap_docs, snap_vecs, strict=True)
            if not clean_type or doc.device_type.strip().lower() == clean_type
        ]

        extracted_codes = set(extract_fault_codes(query))
        if fault_code and fault_code.strip():
            extracted_codes.add(fault_code.strip().upper())

        hits: list[SOPSearchHit] = []
        for row in rows:
            doc_vec = np.asarray(json.loads(row["embedding"]), dtype=np.float32)
            if doc_vec.shape != query_vec.shape or not np.isfinite(doc_vec).all():
                raise StorageError(f"规程 {row['doc_id']} 的向量维度或数值非法。")
            norm = float(np.linalg.norm(doc_vec))
            if norm <= 1e-12:
                raise StorageError(f"规程 {row['doc_id']} 是零向量，请重建索引。")
            # 存储向量未归一化时点积不是余弦（56）：两侧都归一化后再算。
            vector_score = float(np.dot(query_vec, doc_vec / norm))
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
