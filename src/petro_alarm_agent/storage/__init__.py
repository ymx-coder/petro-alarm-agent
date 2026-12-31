"""存储工厂：支持 PostgreSQL (pg_trgm + pgvector) 与离线 SQLite 自动回退。"""

from __future__ import annotations

import logging

from petro_alarm_agent.adapters.embeddings import EmbeddingClient
from petro_alarm_agent.config import Settings
from petro_alarm_agent.storage.base import PetroRepository, pg_trgm_similarity
from petro_alarm_agent.storage.offline_store import OfflineSQLiteRepository
from petro_alarm_agent.storage.postgres_store import PostgresRepository

logger = logging.getLogger("petro_alarm_agent.storage")


def create_repository(settings: Settings, embedding_client: EmbeddingClient) -> PetroRepository:
    """根据配置创建数据库仓库；auto 模式下 PostgreSQL 不可达时自动切换离线 SQLite。"""
    if settings.storage_backend == "postgres" and not settings.database_url.strip():
        raise ValueError("STORAGE_BACKEND=postgres 必须指定 DATABASE_URL。")
    if settings.storage_backend in ("postgres", "auto") and settings.database_url.strip():
        pg_repo = PostgresRepository(settings.database_url, embedding_client)
        if pg_repo.ping():
            logger.info("已连接 PostgreSQL (pg_trgm + pgvector) 后端。")
            return pg_repo
        if settings.storage_backend == "postgres":
            raise RuntimeError("STORAGE_BACKEND=postgres，但无法连接指定的 DATABASE_URL。")
        logger.warning("PostgreSQL 暂不可达，自动降级为离线 SQLite 检索后端。")
    return OfflineSQLiteRepository(settings.offline_db_path, embedding_client)


__all__ = [
    "OfflineSQLiteRepository",
    "PetroRepository",
    "PostgresRepository",
    "create_repository",
    "pg_trgm_similarity",
]
