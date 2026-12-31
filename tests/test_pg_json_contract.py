"""Ordinary PostgreSQL JSON-object contract with synthetic rows and no DB."""

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from petro_alarm_agent.adapters.embeddings import OfflineLSAEmbeddingClient
from petro_alarm_agent.exceptions import StorageError
from petro_alarm_agent.schemas import AlarmRecord, DeviceRecord
from petro_alarm_agent.storage.postgres_store import PostgresRepository


def sample_device():
    return dict(
        device_id="SAMPLE",
        name="sample",
        short_name="sample",
        device_type="sample",
        zone="SAMPLE",
        location="sample",
        explosion_proof_grade="sample",
        status="NORMAL",
        latest_metrics={},
        full_ledger_metadata={},
        last_reported_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def sample_alarm():
    return dict(
        alarm_id="sample",
        device_id="SAMPLE",
        zone="SAMPLE",
        fault_code="SAMPLE",
        severity="LOW",
        title="sample",
        description="sample",
        sensor_payload={},
        triggered_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def repository(monkeypatch):
    repo = PostgresRepository("unused-local-stub", OfflineLSAEmbeddingClient())
    conn = MagicMock()
    cur = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(repo, "_connect", lambda: conn)
    return repo, cur


@pytest.mark.parametrize(
    "field,value",
    [
        ("latest_metrics", []),
        ("full_ledger_metadata", [["sample", 1]]),
        ("latest_metrics", None),
    ],
)
def test_pg_device_read_requires_json_object(monkeypatch, field, value):
    repo, cur = repository(monkeypatch)
    row = sample_device()
    row[field] = value
    cur.fetchone.return_value = row
    cur.fetchall.return_value = []
    with pytest.raises(StorageError, match=field):
        repo.get_device("SAMPLE")


def test_pg_alarm_read_requires_json_object(monkeypatch):
    repo, cur = repository(monkeypatch)
    row = sample_alarm()
    row["sensor_payload"] = []
    cur.fetchall.return_value = [row]
    with pytest.raises(StorageError, match="sensor_payload"):
        repo.get_recent_alarms("SAMPLE")


@pytest.mark.parametrize(
    "invalid_field", ["latest_metrics", "full_ledger_metadata", "sensor_payload"]
)
def test_pg_manifest_does_not_treat_array_as_empty_object(monkeypatch, invalid_field):
    repo, cur = repository(monkeypatch)
    device = sample_device()
    alarm = sample_alarm()
    expected_devices = [DeviceRecord.model_validate(device)]
    expected_alarms = [AlarmRecord.model_validate(alarm)]
    if invalid_field in device:
        device[invalid_field] = []
    else:
        alarm[invalid_field] = []
    cur.fetchall.side_effect = [[], [device], [], [alarm]]
    assert not repo.matches_data_manifest(devices=expected_devices, alarms=expected_alarms, sops=[])


def test_pg_valid_objects_preserve_nested_json(monkeypatch):
    repo, cur = repository(monkeypatch)
    device = sample_device()
    device["latest_metrics"] = {"sample": {"count": 0, "enabled": False}}
    cur.fetchone.return_value = device
    cur.fetchall.return_value = []
    assert repo.get_device("SAMPLE").latest_metrics == device["latest_metrics"]


def test_pg_manifest_accepts_valid_json_objects(monkeypatch):
    repo, cur = repository(monkeypatch)
    device = sample_device()
    alarm = sample_alarm()
    device["latest_metrics"] = {"sample": {"count": 0, "enabled": False}}
    alarm["sensor_payload"] = {"sample": [1, "ordinary"]}
    cur.fetchall.side_effect = [[], [device], [], [alarm]]
    assert repo.matches_data_manifest(
        devices=[DeviceRecord.model_validate(device)],
        alarms=[AlarmRecord.model_validate(alarm)],
        sops=[],
    )
