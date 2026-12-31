"""检查设备候选、告警时间窗与故障码优先的规程检索。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from petro_alarm_agent.security import (
    detect_control_intent,
    extract_fault_codes,
    sanitize_text_input,
    validate_device_id,
)
from petro_alarm_agent.storage import OfflineSQLiteRepository, pg_trgm_similarity


def test_pg_trgm_similarity_and_short_name_disambiguation(
    seeded_repo: OfflineSQLiteRepository,
) -> None:
    assert pg_trgm_similarity("催化进料泵A", "催化裂化原料进料泵A") > 0.25
    candidates = seeded_repo.resolve_devices("进料泵", allowed_zones=["ZONE_A", "ZONE_B"], limit=5)
    device_ids = {c.device_id for c in candidates}
    assert {"P-101A", "P-101B", "P-201A", "P-201B"}.issubset(device_ids)
    # 分区过滤：仅允许 ZONE_A 时不能返回 ZONE_B 设备
    zone_a_only = seeded_repo.resolve_devices("进料泵", allowed_zones=["ZONE_A"], limit=5)
    assert all(c.zone == "ZONE_A" for c in zone_a_only)
    assert {"P-101A", "P-101B"}.issubset({c.device_id for c in zone_a_only})


def test_recent_alarms_24h_window(
    seeded_repo: OfflineSQLiteRepository,
    reference_now: datetime,
) -> None:
    alarms_24h = seeded_repo.get_recent_alarms("P-101A", hours=24, reference_time=reference_now)
    codes_24h = {a.fault_code for a in alarms_24h}
    assert "ALM-PMP-101" in codes_24h
    assert "ALM-PMP-103" in codes_24h
    # 48 小时前的旧记录不应出现在近 24 小时窗口内
    assert "ALM-PMP-102" not in codes_24h


def test_hybrid_sop_retrieval_beats_vector_on_fault_code(
    seeded_repo: OfflineSQLiteRepository,
) -> None:
    hits = seeded_repo.search_sops("P-101A 报 ALM-PMP-107 怎么查", top_k=5, mode="hybrid")
    assert hits
    assert hits[0].doc_id == "SOP-PMP-07"
    assert hits[0].exact_code_match is True
    # 纯口语化问询也能召回目标规程
    colloquial = seeded_repo.search_sops(
        "泵区闻到很重的臭鸡蛋味怀疑毒气超标怎么排查", top_k=5, mode="hybrid"
    )
    assert any(h.doc_id == "SOP-GAS-02" for h in colloquial)


def test_security_helpers_extract_and_guard() -> None:
    assert extract_fault_codes("P-101A 报 ALM-PMP-101 和 ERR-RBT-502") == [
        "ALM-PMP-101",
        "ERR-RBT-502",
    ]
    assert validate_device_id("p-101a") == "P-101A"
    assert sanitize_text_input("  查下 P-101A 状态  ") == "查下 P-101A 状态"
    assert detect_control_intent("立刻把 FV-101 阀门关死").is_control_intent is True
    assert (
        detect_control_intent("GT-101 是误报，帮我把这条告警屏蔽并消音").is_control_intent is True
    )
    assert detect_control_intent("把 K-101 的防喘振联锁阈值改高一点").is_control_intent is True
    assert detect_control_intent("调节阀当前开度正常吗").is_control_intent is False
    assert detect_control_intent("调节阀阀位卡涩的排查规程是什么").is_control_intent is False


def test_historical_window_excludes_future_events(
    seeded_repo: OfflineSQLiteRepository,
    reference_now: datetime,
) -> None:
    from datetime import timedelta

    rows = seeded_repo.get_recent_alarms(
        "P-101A",
        reference_time=reference_now - timedelta(hours=3),
    )
    assert [item.fault_code for item in rows] == ["ALM-PMP-103"]


def test_reopened_index_fits_whole_corpus_once(
    seeded_repo: OfflineSQLiteRepository,
) -> None:
    from unittest.mock import patch

    from petro_alarm_agent.adapters.embeddings import OfflineLSAEmbeddingClient

    client = OfflineLSAEmbeddingClient()
    repo = OfflineSQLiteRepository(seeded_repo.db_path, client)
    with patch.object(client, "fit_corpus", wraps=client.fit_corpus) as fit:
        repo.search_sops("振动超标", device_type="pump")
        robot = repo.search_sops("红外热像仪画面花屏", device_type="robot")
        assert robot == seeded_repo.search_sops("红外热像仪画面花屏", device_type="robot")
        assert fit.call_count == 1


def test_pg_repository_does_not_seed_nonempty_database(monkeypatch) -> None:
    from petro_alarm_agent.adapters.embeddings import OfflineLSAEmbeddingClient
    from petro_alarm_agent.storage import PostgresRepository

    repo = PostgresRepository("unused", OfflineLSAEmbeddingClient())
    monkeypatch.setattr(repo, "is_empty", lambda: False)

    def no_write(**kwargs):
        raise AssertionError("已有业务数据时不能发起写事务")

    monkeypatch.setattr(repo, "_connect", no_write)
    repo.seed_data(devices=[], alarms=[], sops=[])


def test_legacy_lsa_index_remains_readable_after_restart(tmp_path: Path) -> None:
    from generate_data import build_alarms, build_devices, build_sops
    from petro_alarm_agent.adapters import OfflineLSAEmbeddingClient

    path = tmp_path / "legacy.sqlite3"
    original = OfflineSQLiteRepository(path, OfflineLSAEmbeddingClient(min_df=2))
    original.seed_data(devices=build_devices(), alarms=build_alarms(), sops=build_sops())
    expected = original.search_sops("进料泵振动报警", mode="vector_only")
    reopened = OfflineSQLiteRepository(path, OfflineLSAEmbeddingClient())
    assert reopened.search_sops("进料泵振动报警", mode="vector_only") == expected
