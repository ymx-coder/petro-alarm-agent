"""fix100 收尾回归：85 数据目录、99 readyz 真查、版本对齐、SOP 生成格式。

85：源码树保持项目 data/，wheel（site-packages）默认用户数据目录，
DATA_DIR 环境变量优先，只读资源走 importlib.resources。
99：/readyz 分项真查存储/审计/落盘/LLM 与 embedding 模式，关键失败 503。
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import fetch_public_sops
from petro_alarm_agent import __version__
from petro_alarm_agent.adapters.llm import OfflineSchemaRouterLLM
from petro_alarm_agent.api import app as app_module
from petro_alarm_agent.api.app import create_app
from petro_alarm_agent.auth import AuthService
from petro_alarm_agent.config import (
    Settings,
    bundled_resource_path,
    default_data_dir,
    default_offline_db_path,
    default_prompts_dir,
    running_from_source_tree,
    user_data_dir,
)
from petro_alarm_agent.storage.audit_store import AuditStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRONG_SECRET = "fix100-e-strong-secret-0123456789abcdef"


# ---------------------------------------------------------------------------
# 85：data_dir 默认按安装形态推导
# ---------------------------------------------------------------------------


def test_85_source_tree_keeps_project_data_dir() -> None:
    assert running_from_source_tree() is True
    assert default_data_dir(environ={}) == PROJECT_ROOT / "data"
    assert default_offline_db_path(environ={}) == PROJECT_ROOT / "data" / "petro_alarm.sqlite3"
    assert default_prompts_dir(environ={}) == PROJECT_ROOT / "prompts"


def test_85_wheel_install_uses_user_data_dir(tmp_path: Path) -> None:
    pkg = tmp_path / "site-packages" / "petro_alarm_agent"
    pkg.mkdir(parents=True)
    home = tmp_path / "home"
    assert running_from_source_tree(pkg) is False
    data_dir = default_data_dir(package_dir=pkg, environ={}, platform="linux", home=home)
    assert data_dir == home / ".local" / "share" / "petro-alarm-agent"
    assert tmp_path / "site-packages" not in data_dir.parents
    offline = default_offline_db_path(package_dir=pkg, environ={}, platform="linux", home=home)
    assert offline == data_dir / "petro_alarm.sqlite3"
    # 只读资源在包内，不指向 site-packages 上层的 prompts/
    assert default_prompts_dir(package_dir=pkg, environ={}) == pkg / "resources" / "prompts"


def test_85_src_layout_without_pyproject_is_not_source_tree(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "petro_alarm_agent"
    pkg.mkdir(parents=True)
    home = tmp_path / "home"
    assert running_from_source_tree(pkg) is False
    assert default_data_dir(
        package_dir=pkg, environ={}, platform="linux", home=home
    ) == home / ".local" / "share" / "petro-alarm-agent"
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    assert running_from_source_tree(pkg) is True
    assert default_data_dir(package_dir=pkg, environ={}) == tmp_path / "data"


def test_85_user_data_dir_platforms(tmp_path: Path) -> None:
    home = tmp_path / "home"
    assert user_data_dir(environ={}, platform="linux", home=home) == (
        home / ".local" / "share" / "petro-alarm-agent"
    )
    assert user_data_dir(
        environ={"XDG_DATA_HOME": "/tmp/xdg-data"}, platform="linux", home=home
    ) == Path("/tmp/xdg-data/petro-alarm-agent")
    # 相对 XDG 按规范忽略，回退 ~/.local/share
    assert user_data_dir(
        environ={"XDG_DATA_HOME": "relative/xdg"}, platform="linux", home=home
    ) == home / ".local" / "share" / "petro-alarm-agent"
    assert user_data_dir(
        environ={"LOCALAPPDATA": "/mnt/c/Users/x/AppData/Local"},
        platform="win32",
        home=home,
    ) == Path("/mnt/c/Users/x/AppData/Local/petro-alarm-agent")
    assert user_data_dir(environ={}, platform="win32", home=home) == (
        home / "AppData" / "Local" / "petro-alarm-agent"
    )


def test_85_data_dir_env_wins_over_install_layout(tmp_path: Path) -> None:
    pkg = tmp_path / "site-packages" / "petro_alarm_agent"
    pkg.mkdir(parents=True)
    env = {"DATA_DIR": str(tmp_path / "custom-data")}
    assert default_data_dir(package_dir=pkg, environ=env) == tmp_path / "custom-data"
    assert default_data_dir(environ=env) == tmp_path / "custom-data"
    assert default_offline_db_path(environ=env) == (
        tmp_path / "custom-data" / "petro_alarm.sqlite3"
    )


def test_85_settings_env_and_explicit_field_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "env-data"))
    monkeypatch.delenv("OFFLINE_DB_PATH", raising=False)
    cfg = Settings(_env_file=None)
    assert cfg.data_dir == tmp_path / "env-data"
    # 只给 DATA_DIR 时离线库跟随同一目录，不落回源码树/库目录
    assert cfg.offline_db_path == tmp_path / "env-data" / "petro_alarm.sqlite3"
    explicit = Settings(_env_file=None, data_dir=tmp_path / "explicit-data")
    assert explicit.data_dir == tmp_path / "explicit-data"
    assert explicit.offline_db_path == tmp_path / "explicit-data" / "petro_alarm.sqlite3"


def test_85_bundled_readonly_resources_via_importlib() -> None:
    prompt = bundled_resource_path("resources", "prompts", "v2_final.json")
    assert prompt.is_file()
    schema = bundled_resource_path("resources", "schemas", "tool_calls.schema.json")
    assert schema.is_file()


# ---------------------------------------------------------------------------
# 版本对齐
# ---------------------------------------------------------------------------


def test_version_aligned_with_pyproject() -> None:
    data = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == "0.2.0"
    assert __version__ == data["project"]["version"]


# ---------------------------------------------------------------------------
# 99：readyz 真查
# ---------------------------------------------------------------------------


def _make_app(seeded_repo: Any, tmp_path: Path, **cfg_overrides: Any):
    cfg_kwargs: dict[str, Any] = {
        "_env_file": None,
        "app_env": "development",
        "auth_secret_key": STRONG_SECRET,
        "llm_mode": "mock",
        "embedding_mode": "offline",
        "storage_backend": "offline",
        "data_dir": tmp_path,
    }
    cfg_kwargs.update(cfg_overrides)
    cfg = Settings(**cfg_kwargs)
    auth = AuthService(secret_key=STRONG_SECRET)
    audit = AuditStore(tmp_path / "audit.sqlite3")
    app = create_app(settings=cfg, repository=seeded_repo, audit_store=audit, auth_service=auth)
    return app, cfg, audit


def test_99_readyz_healthy_reports_all_checks(seeded_repo: Any, tmp_path: Path) -> None:
    app, _cfg, _audit = _make_app(seeded_repo, tmp_path)
    with TestClient(app) as client:
        resp = client.get("/readyz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ready"] is True
    assert body["storage_backend"] == "offline_sqlite"
    assert body["auth_scheme"] == "HS256_BEARER_JWT"
    assert set(body["checks"]) == {
        "lifecycle",
        "storage",
        "audit",
        "persistence",
        "llm",
        "embedding",
    }
    assert all(check["status"] == "ok" for check in body["checks"].values())
    # 未鉴权探针不泄漏绝对路径
    assert str(tmp_path) not in resp.text


def test_99_readyz_before_startup_is_503(seeded_repo: Any, tmp_path: Path) -> None:
    app, _cfg, _audit = _make_app(seeded_repo, tmp_path)
    resp = TestClient(app).get("/readyz")  # 不进 lifespan，启动未完成
    assert resp.status_code == 503
    body = resp.json()
    assert body["ready"] is False
    assert body["checks"]["lifecycle"]["status"] == "error"


def test_99_readyz_storage_down_is_503(
    seeded_repo: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _cfg, _audit = _make_app(seeded_repo, tmp_path)
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        monkeypatch.setattr(seeded_repo, "ping", lambda: False)
        resp = client.get("/readyz")
    assert resp.status_code == 503
    body = resp.json()
    assert body["ready"] is False
    assert body["checks"]["storage"]["status"] == "error"
    assert body["checks"]["persistence"]["status"] == "ok"


def test_99_readyz_unwritable_data_dir_is_503(seeded_repo: Any, tmp_path: Path) -> None:
    app, cfg, _audit = _make_app(seeded_repo, tmp_path)
    blocker = tmp_path / "blocker-file"
    blocker.write_text("not a directory", encoding="utf-8")
    with TestClient(app) as client:
        cfg.data_dir = blocker
        resp = client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json()["checks"]["persistence"]["status"] == "error"


def test_99_readyz_audit_db_missing_is_503(seeded_repo: Any, tmp_path: Path) -> None:
    app, _cfg, audit = _make_app(seeded_repo, tmp_path)
    with TestClient(app) as client:
        audit.db_path.unlink()
        resp = client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json()["checks"]["audit"]["status"] == "error"


def test_99_readyz_llm_mode_mismatch_is_503(seeded_repo: Any, tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        app_env="development",
        auth_secret_key=STRONG_SECRET,
        llm_mode="openai",
        llm_base_url="http://127.0.0.1:9/v1",
        embedding_mode="offline",
        storage_backend="offline",
        data_dir=tmp_path,
    )
    app = create_app(
        settings=cfg,
        repository=seeded_repo,
        audit_store=AuditStore(tmp_path / "audit.sqlite3"),
        auth_service=AuthService(secret_key=STRONG_SECRET),
        llm_client=OfflineSchemaRouterLLM(),  # 显式 openai 却实际离线 = 静默降级
    )
    with TestClient(app) as client:
        resp = client.get("/readyz")
    assert resp.status_code == 503
    body = resp.json()
    assert body["checks"]["llm"]["status"] == "error"
    assert body["checks"]["embedding"]["status"] == "ok"


def test_99_readyz_embedding_mode_mismatch_is_503(
    seeded_repo: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        app_module,
        "create_embedding_client",
        lambda cfg: SimpleNamespace(mode="offline_lsa"),
    )
    app, _cfg, _audit = _make_app(
        seeded_repo,
        tmp_path,
        embedding_mode="openai",
        embedding_base_url="http://127.0.0.1:9/v1",
    )
    with TestClient(app) as client:
        resp = client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json()["checks"]["embedding"]["status"] == "error"


def test_99_readyz_auto_offline_fallback_is_degraded_not_503(
    seeded_repo: Any, tmp_path: Path
) -> None:
    app, _cfg, _audit = _make_app(seeded_repo, tmp_path, llm_mode="auto", embedding_mode="auto")
    with TestClient(app) as client:
        resp = client.get("/readyz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ready"] is True
    assert body["checks"]["llm"]["status"] == "degraded"
    assert body["checks"]["llm"]["critical"] is False


# ---------------------------------------------------------------------------
# 4：fetch_public_sops 生成格式与 96 条一致
# ---------------------------------------------------------------------------


def test_fetch_excerpt_never_hard_truncates() -> None:
    text = "第一句完整的话在这里。" + "第二句也完整无缺地写完。" * 30
    excerpt = fetch_public_sops._trim_to_sentences(text, 60)
    assert len(excerpt) <= 60
    assert excerpt.endswith("。")
    assert excerpt in text
    # 首句超预算时跳到能装下的整句，不切残句
    long_first = "长" * 100 + "。短句完整。"
    assert fetch_public_sops._trim_to_sentences(long_first, 20) == "短句完整。"
    # 全文无完整句子直接报错，不补句号冒充
    with pytest.raises(ValueError, match="残句"):
        fetch_public_sops._trim_to_sentences("没有句号的半截话" * 10, 50)


def test_fetch_select_best_excerpt_whole_sentences() -> None:
    lead = "离心泵是靠叶轮旋转输送液体的机器。" + "它的结构包括泵壳与轴封装置。" * 5
    focus = "轴承振动超标时应核对三向振动有效值。" + "频谱特征能区分不平衡与滚道损伤。" * 5
    excerpt = fetch_public_sops._select_best_excerpt(
        f"{lead}\n\n{focus}", ("振动", "轴承"), max_chars=280
    )
    assert len(excerpt) <= 280
    assert excerpt.endswith("。")
    assert "轴承振动超标时应核对三向振动有效值。" in excerpt


def test_fetch_build_format_matches_96() -> None:
    sentence = "这是公开工程原理的完整句子，用于验证节选整句拼装与哈希复算。"
    extract = (sentence * 8) + "\n\n" + (sentence * 8)
    fetched = {}
    for row in fetch_public_sops.PUBLIC_SOP_MAPPING:
        wiki_title = row[5]
        fetched[wiki_title] = {
            "requested_title": wiki_title,
            "resolved_title": wiki_title,
            "url": f"https://zh.wikipedia.org/wiki/{wiki_title}",
            "revid": 123456,
            "rev_timestamp": "2026-01-01T00:00:00Z",
            "extract": extract,
        }
    sops, sources = fetch_public_sops._build_sops_and_sources(fetched)
    assert len(sops) == len(sources) == len(fetch_public_sops.PUBLIC_SOP_MAPPING)
    by_id = {item["doc_id"]: item for item in sops}
    for item in sops:
        assert item["content"].startswith("【公开工程原理节选】")
        excerpt = item["content"].split("【现场只读核查要点】")[0]
        excerpt = excerpt.replace("【公开工程原理节选】", "")
        assert len(excerpt) < 281
        assert excerpt.rstrip().endswith(("。", "！", "？", "）", ")"))
        assert "rev.123456" in item["citation"]
    for source in sources:
        assert list(source) == [
            "doc_id",
            "wiki_title",
            "url",
            "revid",
            "rev_timestamp",
            "license",
            "content_sha256",
        ]
        content = by_id[source["doc_id"]]["content"]
        assert source["content_sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()

    manifest = fetch_public_sops._build_manifest(
        sops, sources, fetched_at_utc="2026-01-01T00:00:00+00:00"
    )
    on_disk = json.loads(
        (PROJECT_ROOT / "data" / "public_sops_sources.json").read_text(encoding="utf-8")
    )
    assert manifest["hash_definition"] == on_disk["hash_definition"]
    assert manifest["excerpt_note"] == on_disk["excerpt_note"]
    assert manifest["documents_count"] == len(sops)
    assert manifest["sources"] is sources
