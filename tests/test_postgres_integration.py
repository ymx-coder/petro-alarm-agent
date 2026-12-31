"""针对显式指定、已载入固定样例的 PostgreSQL 库执行只读核对。"""

import os

import pytest

from petro_alarm_agent.adapters import OfflineLSAEmbeddingClient
from petro_alarm_agent.storage import PostgresRepository

pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"), reason="未指定独立的 PostgreSQL 演示库"
)


def test_postgres_replay_after_restart(reference_now) -> None:
    """重新创建仓库，验证持久化向量与重启后拟合的语义空间一致。"""
    repo = PostgresRepository(
        os.environ["TEST_POSTGRES_URL"], OfflineLSAEmbeddingClient(dimension=128)
    )
    assert repo.ping() and not repo.is_empty()

    candidates = repo.resolve_devices("进料泵", allowed_zones=["ZONE_A"])
    assert {"P-101A", "P-101B"} <= {device.device_id for device in candidates}
    assert {device.zone for device in candidates} == {"ZONE_A"}
    assert not repo.resolve_devices("进料泵", allowed_zones=[])

    recent = repo.get_recent_alarms("P-101A", reference_time=reference_now)
    assert recent[0].fault_code == "ALM-PMP-101"
    hits = repo.search_sops("进料泵振动异常", fault_code=recent[0].fault_code, device_type="pump")
    assert hits[0].doc_id == "SOP-PMP-01"
    assert hits[0].citation
