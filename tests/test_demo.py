"""以值班员看到的响应检查整个演示，避免在脚本中偷偷复用本机服务。"""

from pathlib import Path

import pytest

from demo import run_demo


def test_demo_replays_in_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 即使终端指向另一套服务，也只能使用临时库、临时身份和演示数据。
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OFFLINE_DB_PATH", str(tmp_path / "main.sqlite3"))
    monkeypatch.setenv("LLM_MODE", "openai")
    monkeypatch.setenv("EMBEDDING_MODE", "openai")

    output = run_demo()

    assert not list(tmp_path.iterdir())
    assert "Bearer " not in output and "access_token" not in output
    assert "P-101A" in output and "P-101B" in output
    assert "ALARM" in output and "2026-09-15T09:59:00" in output
    assert "ALM-PMP-101" in output and "ALM-PMP-103" in output
    assert "ALM-001" in output and "SOP-PMP-01" in output
    assert "session_meta → interrupt_required → done" in output
    assert "WO-DEMO-01" in output and "没有下发设备指令" in output
