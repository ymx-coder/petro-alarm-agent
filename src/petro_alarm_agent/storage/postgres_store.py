"""PostgreSQL (pg_trgm + pgvector) 存储与混合检索实现。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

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
    validate_hours,
    validate_resolve_limit,
    validate_search_mode,
    validate_top_k,
)
from petro_alarm_agent.storage.sop_index import SOPIndex

logger = logging.getLogger("petro_alarm_agent.storage.postgres")


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _json_object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise StorageError(f"PostgreSQL 字段 {field} 必须为 JSON 对象。")
    return dict(value)


def _normalize_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class PostgresRepository(PetroRepository):
    """基于 PostgreSQL `pg_trgm` 与 `pgvector` 的真实 SQL 后端。"""

    backend_name = "postgres_pgvector_pgtrgm"

    def __init__(self, database_url: str, embedding_client: EmbeddingClient) -> None:
        self.database_url = database_url
        self._index = SOPIndex(embedding_client)
        self._pool_lock = Lock()
        self._pool: ConnectionPool | None = None
        self._closed = False

    def _read_pool(self) -> ConnectionPool:
        with self._pool_lock:
            if self._closed:
                raise StorageError("PostgreSQL repository is closed")
            if self._pool is None:
                pool = ConnectionPool(
                    self.database_url,
                    kwargs={
                        "row_factory": dict_row,
                        "connect_timeout": 3,
                        "options": "-c statement_timeout=5000 -c default_transaction_read_only=on",
                    },
                    min_size=0,
                    max_size=8,
                    timeout=3,
                    open=False,
                )
                try:
                    pool.open()
                except BaseException:
                    pool.close()
                    raise
                self._pool = pool
            return self._pool

    def close(self) -> None:
        """Release idle sessions; borrowed sessions are discarded on return."""
        with self._pool_lock:
            self._closed = True
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    @contextmanager
    def _connect(
        self, *, seed: bool = False, long: bool = False, repeatable_read: bool = False
    ) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        # Bootstrap is infrequent and must never reuse a read-only pooled session.
        if seed:
            try:
                conn = psycopg.connect(
                    self.database_url,
                    row_factory=dict_row,
                    connect_timeout=3,
                    options=f"-c statement_timeout={30000 if long else 5000}",
                )
            except Exception as exc:
                raise StorageError("无法连接 PostgreSQL 数据库，请检查服务与连接配置。") from exc
            with conn:
                yield conn
            return

        try:
            pool = self._read_pool()
            conn = pool.getconn()
        except Exception as exc:
            raise StorageError("无法连接 PostgreSQL 数据库，请检查服务与连接配置。") from exc
        try:
            # Connection context commits/rolls back; pool.putconn() returns the
            # idle session. SET TRANSACTION MUST precede SET LOCAL to avoid ActiveSqlTransaction.
            with conn:
                if repeatable_read:
                    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                if long:
                    conn.execute("SET LOCAL statement_timeout = 30000")
                yield conn
        finally:
            pool.putconn(conn)

    def ping(self) -> bool:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
            return True
        except Exception:
            return False

    @staticmethod
    def _tables_empty(cur: psycopg.Cursor[dict[str, Any]]) -> bool:
        cur.execute("""
            SELECT NOT (
                EXISTS (SELECT 1 FROM devices)
             OR EXISTS (SELECT 1 FROM alarms)
             OR EXISTS (SELECT 1 FROM device_aliases)
             OR EXISTS (SELECT 1 FROM sop_documents)
            ) AS empty
        """)
        return bool(cur.fetchone()["empty"])

    def is_empty(self) -> bool:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                return self._tables_empty(cur)
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 状态查询失败，请稍后重试。") from exc

    def seed_data(
        self,
        *,
        devices: list[DeviceRecord],
        alarms: list[AlarmRecord],
        sops: list[SOPDocument],
    ) -> None:
        """仅向四张全部为空的表写入样例，重复初始化不覆盖在用台账。"""
        try:
            self._seed_data(devices=devices, alarms=alarms, sops=sops)
        except StorageError:
            raise
        except Exception as exc:
            # 种子写入的原始 psycopg/向量异常统一成 StorageError（67）。
            raise StorageError("PostgreSQL 样例数据写入失败，请核查数据库与向量配置。") from exc

    def _seed_data(
        self,
        *,
        devices: list[DeviceRecord],
        alarms: list[AlarmRecord],
        sops: list[SOPDocument],
    ) -> None:
        if not self.is_empty():
            logger.info("PostgreSQL 已含业务数据，跳过样例初始化。")
            return
        # 固定顺序，以便进程重启时按 doc_id 重新拟合同一份本地 LSA。
        sops = sorted(sops, key=lambda doc: doc.doc_id)
        sop_vectors = self._index.embed_documents(sops)

        with self._connect(seed=True) as conn, conn.cursor() as cur:
            cur.execute(
                "LOCK TABLE devices, device_aliases, alarms, sop_documents IN SHARE ROW EXCLUSIVE MODE"
            )
            if not self._tables_empty(cur):
                return
            for dev in devices:
                dev_id = dev.device_id.strip().upper()
                cur.execute(
                    """
                    INSERT INTO devices (
                        device_id, name, short_name, device_type, zone, location,
                        explosion_proof_grade, status, latest_metrics,
                        full_ledger_metadata, last_reported_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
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
                        _normalize_utc(dev.last_reported_at),
                    ),
                )
                for alias in dev.aliases:
                    cur.execute(
                        "INSERT INTO device_aliases (device_id, alias) VALUES (%s, %s)",
                        (dev_id, alias),
                    )
            for alarm in alarms:
                cur.execute(
                    """
                    INSERT INTO alarms (
                        alarm_id, device_id, zone, fault_code, severity,
                        title, description, sensor_payload, triggered_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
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
                        _normalize_utc(alarm.triggered_at),
                    ),
                )
            for doc, vec in zip(sops, sop_vectors, strict=True):
                cur.execute(
                    """
                    INSERT INTO sop_documents (
                        doc_id, title, section, device_type, fault_codes,
                        keywords, content, citation, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                    """,
                    (
                        doc.doc_id,
                        doc.title,
                        doc.section,
                        doc.device_type.strip().lower(),
                        [c.strip().upper() for c in doc.fault_codes],
                        doc.keywords,
                        doc.content,
                        doc.citation,
                        _vector_literal(vec.tolist()),
                    ),
                )
            conn.commit()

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
        normalized_zones = [z.strip().upper() for z in allowed_zones]
        # 先按操作员分区过滤。中文短别名使用精确相等兜底，兼容不同数据库排序区域。
        sql = """
            WITH candidates AS (
                SELECT d.device_id, d.name, d.short_name, d.zone, d.location, d.status,
                       GREATEST(
                           CASE WHEN lower(%(q)s) IN (lower(d.device_id), lower(d.name), lower(d.short_name))
                                 OR bool_or(lower(a.alias) = lower(%(q)s))
                                THEN 1.0 ELSE 0.0 END,
                           similarity(d.name, %(q)s),
                           similarity(d.short_name, %(q)s),
                           similarity(d.device_id, %(q)s),
                           COALESCE(MAX(similarity(a.alias, %(q)s)), 0.0)
                       ) AS sim
                  FROM devices d
                  LEFT JOIN device_aliases a ON a.device_id = d.device_id
                 WHERE UPPER(d.zone) = ANY(%(zones)s)
                 GROUP BY d.device_id
            )
            SELECT * FROM candidates WHERE sim >= 0.15
            ORDER BY sim DESC, device_id ASC
            LIMIT %(limit)s
        """
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(sql, {"q": query.strip(), "zones": normalized_zones, "limit": limit})
                rows = cur.fetchall()
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 设备消歧查询失败，请稍后重试。") from exc
        return [
            DeviceCandidate(
                device_id=str(row["device_id"]).strip().upper(),
                name=row["name"],
                short_name=row["short_name"],
                zone=str(row["zone"]).strip().upper(),
                location=row["location"],
                status=row["status"],
                similarity=round(float(row["sim"]), 4),
                matched_by="postgres_pg_trgm",
            )
            for row in rows
        ]

    def get_device(self, device_id: str) -> DeviceRecord | None:
        normalized_id = device_id.strip().upper()
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM devices WHERE UPPER(device_id) = %s", (normalized_id,)
                )
                row = cur.fetchone()
                if not row:
                    return None
                cur.execute(
                    "SELECT alias FROM device_aliases WHERE UPPER(device_id) = %s",
                    (normalized_id,),
                )
                aliases = [r["alias"] for r in cur.fetchall()]
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 设备查询失败，请稍后重试。") from exc
        return DeviceRecord(
            device_id=row["device_id"],
            name=row["name"],
            short_name=row["short_name"],
            device_type=row["device_type"],
            zone=row["zone"],
            location=row["location"],
            explosion_proof_grade=row["explosion_proof_grade"],
            status=row["status"],
            latest_metrics=_json_object(row["latest_metrics"], "latest_metrics"),
            full_ledger_metadata=_json_object(row["full_ledger_metadata"], "full_ledger_metadata"),
            aliases=aliases,
            last_reported_at=_normalize_utc(row["last_reported_at"]),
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
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM alarms
                    WHERE UPPER(device_id) = %s AND triggered_at BETWEEN %s AND %s
                    ORDER BY triggered_at DESC, alarm_id ASC
                    """,
                    (normalized_id, cutoff, ref),
                )
                rows = cur.fetchall()
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 告警查询失败，请稍后重试。") from exc
        return [
            AlarmRecord(
                alarm_id=row["alarm_id"],
                device_id=row["device_id"],
                zone=row["zone"],
                fault_code=row["fault_code"],
                severity=row["severity"],
                title=row["title"],
                description=row["description"],
                sensor_payload=_json_object(row["sensor_payload"], "sensor_payload"),
                triggered_at=_normalize_utc(row["triggered_at"]),
            )
            for row in rows
        ]

    @staticmethod
    def _fetch_sops(cur: psycopg.Cursor[dict[str, Any]]) -> tuple[list[SOPDocument], list[list[float]]]:
        cur.execute("""
            SELECT doc_id, title, section, device_type, fault_codes, keywords, content, citation,
                   embedding::text AS embedding
              FROM sop_documents ORDER BY doc_id
        """)
        rows = cur.fetchall()
        return (
            [SOPDocument.model_validate(row) for row in rows],
            [json.loads(row["embedding"]) for row in rows],
        )

    def _load_sops(self) -> tuple[list[SOPDocument], list[list[float]]]:
        try:
            with self._connect(long=True) as conn, conn.cursor() as cur:
                return self._fetch_sops(cur)
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 规程读取失败，请稍后重试。") from exc

    def _sop_manifest_matches(
        self, actual: list[SOPDocument], vectors: list[list[float]], expected: list[SOPDocument]
    ) -> bool:
        expected_sorted = sorted(expected, key=lambda doc: doc.doc_id)
        if actual != expected_sorted:
            return False
        # 文本相等不代表向量没被换（58）：核维度、单位范数与编码器指纹。
        return self._index.verify_stored_embeddings(actual, vectors)

    def matches_sop_manifest(self, expected: list[SOPDocument]) -> bool:
        """回放时核对实际入库的文本、故障码、出处与 embedding 指纹（58）。"""
        actual, vectors = self._load_sops()
        return self._sop_manifest_matches(actual, vectors, expected)

    def matches_data_manifest(
        self,
        *,
        devices: list[DeviceRecord],
        alarms: list[AlarmRecord],
        sops: list[SOPDocument],
    ) -> bool:
        """单事务快照内全量核对 devices/alarms/sops+embedding（68）。

        四张表在同一 REPEATABLE READ 只读事务里读取，避免核对途中并发写入
        造成跨表拼接出一个从未存在过的清单状态。
        """
        try:
            with self._connect() as conn, conn.cursor() as cur:
                # 事务内第一条语句即定隔离级别，之后四表读取同属一个快照。
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                actual_sops, vectors = self._fetch_sops(cur)
                cur.execute("SELECT * FROM devices ORDER BY device_id")
                dev_rows = cur.fetchall()
                cur.execute("SELECT device_id, alias FROM device_aliases ORDER BY device_id, alias")
                alias_rows = cur.fetchall()
                cur.execute("SELECT * FROM alarms ORDER BY alarm_id")
                alarm_rows = cur.fetchall()
                conn.rollback()
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 清单核对失败，请稍后重试。") from exc

        if not self._sop_manifest_matches(actual_sops, vectors, sops):
            return False
        if any(
            not isinstance(row[field], dict)
            for row in dev_rows
            for field in ("latest_metrics", "full_ledger_metadata")
        ) or any(not isinstance(row["sensor_payload"], dict) for row in alarm_rows):
            return False

        alias_map: dict[str, list[str]] = {}
        for row in alias_rows:
            alias_map.setdefault(str(row["device_id"]).strip().upper(), []).append(row["alias"])

        actual_devices = [
            DeviceRecord(
                device_id=row["device_id"],
                name=row["name"],
                short_name=row["short_name"],
                device_type=row["device_type"],
                zone=row["zone"],
                location=row["location"],
                explosion_proof_grade=row["explosion_proof_grade"],
                status=row["status"],
                latest_metrics=_json_object(row["latest_metrics"], "latest_metrics"),
                full_ledger_metadata=_json_object(row["full_ledger_metadata"], "full_ledger_metadata"),
                aliases=sorted(alias_map.get(str(row["device_id"]).strip().upper(), [])),
                last_reported_at=_normalize_utc(row["last_reported_at"]).astimezone(UTC),
            )
            for row in dev_rows
        ]
        expected_devices = [
            dev.model_copy(
                update={
                    "aliases": sorted(dev.aliases),
                    "last_reported_at": _normalize_utc(dev.last_reported_at).astimezone(UTC),
                }
            )
            for dev in sorted(devices, key=lambda d: d.device_id)
        ]
        if actual_devices != expected_devices:
            return False

        actual_alarms = [
            AlarmRecord(
                alarm_id=row["alarm_id"],
                device_id=row["device_id"],
                zone=row["zone"],
                fault_code=row["fault_code"],
                severity=row["severity"],
                title=row["title"],
                description=row["description"],
                sensor_payload=_json_object(row["sensor_payload"], "sensor_payload"),
                triggered_at=_normalize_utc(row["triggered_at"]).astimezone(UTC),
            )
            for row in alarm_rows
        ]
        expected_alarms = [
            a.model_copy(update={"triggered_at": _normalize_utc(a.triggered_at).astimezone(UTC)})
            for a in sorted(alarms, key=lambda x: x.alarm_id)
        ]
        return actual_alarms == expected_alarms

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
        # 先在短只读事务内读取规程快照后立即释放连接，避免在事务内阻塞等待远程 Embedding。
        try:
            with self._connect(long=True, repeatable_read=True) as conn, conn.cursor() as cur:
                snapshot = self._fetch_sops(cur)
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 规程快照读取失败，请稍后重试。") from exc

        # 在数据库连接外完成 Embedding 向量计算与过滤集一致性校验（69）
        vector = self._index.query(
            query,
            lambda: snapshot,
            include=(lambda doc: doc.device_type.strip().lower() == clean_type)
            if clean_type
            else None,
        )
        if vector is None:
            return []

        try:
            with self._connect(long=True) as conn, conn.cursor() as cur:
                return self._search_sops_sql(cur, query, vector, fault_code, clean_type, top_k, mode)
        except StorageError:
            raise
        except psycopg.Error as exc:
            raise StorageError("PostgreSQL 规程检索失败，请稍后重试。") from exc

    def _search_sops_sql(self, cur, query, vector, fault_code, clean_type, top_k, mode):
        codes = set(extract_fault_codes(query))
        if fault_code and fault_code.strip():
            codes.add(fault_code.strip().upper())

        # 对当前小型规程库使用 pgvector 精确余弦距离。出现零向量时余弦未定义，
        # 归零后再按文档 ID 稳定排序，避免 NaN 升到前排。
        sql = """
            WITH candidates AS (
                SELECT doc_id, title, section, fault_codes, content, citation,
                       COALESCE(NULLIF(1.0 - (embedding <=> %(query)s::vector),
                                       'NaN'::float8), 0.0) AS vec_score,
                       (fault_codes && %(codes)s::text[]) AS exact_match
                  FROM sop_documents
                 WHERE (%(kind)s::text IS NULL OR LOWER(device_type) = %(kind)s::text)
            )
            SELECT *, vec_score + CASE WHEN exact_match THEN 2.0 ELSE 0.0 END AS total_score
              FROM candidates
             ORDER BY exact_match DESC, vec_score DESC, doc_id ASC
             LIMIT %(limit)s
        """
        params = {
            "query": _vector_literal(vector.tolist()),
            "codes": sorted(codes) if mode == "hybrid" else [],
            "kind": clean_type,
            "limit": top_k,
        }
        cur.execute(sql, params)
        rows = cur.fetchall()

        return [
            SOPSearchHit(
                doc_id=row["doc_id"],
                title=row["title"],
                section=row["section"],
                fault_codes=[str(c).strip().upper() for c in row["fault_codes"]],
                excerpt=row["content"][:180] + ("..." if len(row["content"]) > 180 else ""),
                citation=row["citation"],
                score=round(float(row["total_score"]), 4),
                exact_code_match=bool(row["exact_match"]),
                vector_score=round(float(row["vec_score"]), 4),
            )
            for row in rows
        ]
