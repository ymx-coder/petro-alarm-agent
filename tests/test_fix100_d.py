"""fix100 第 76-100 条回归：前端行为测试（Node VM 真执行）+ 部署/数据一致性。

前端部分不再只查子串（86）：把 index.html 的脚本放进 Node vm，桩掉 DOM/fetch，
逐条驱动 login/actIncident/loadPending/resumeInterrupt/sendStream 等真实函数，
断言状态变化。无 Node 的环境跳过行为部分，静态/部署断言仍执行。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = PROJECT_ROOT / "src" / "petro_alarm_agent" / "api" / "static" / "index.html"

HARNESS = r"""
const vm = require("vm");
class El {
  constructor(id) {
    this.id = id || ""; this.value = ""; this.textContent = "";
    this.disabled = false; this.style = {}; this.className = "";
    this.children = []; this.listeners = {};
  }
  appendChild(c) { this.children.push(c); return c; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev) { (this.listeners[ev] || []).forEach((f) => f()); }
  focus() { this.focused = true; }
}
const elements = {};
const defaults = {operatorId: "op_zone_a", sessionId: "web-duty-01",
  incDevice: "P-101A", incAlarm: "ALM-001"};
function getEl(id) {
  if (!elements[id]) { elements[id] = new El(id); elements[id].value = defaults[id] || ""; }
  return elements[id];
}
const actBtns = [new El("act1"), new El("act2"), new El("act3"), new El("act4"), new El("act5")];
const documentStub = {
  getElementById: getEl,
  querySelectorAll: (sel) => (sel === ".act-btn" ? actBtns : []),
  createElement: () => new El(""),
  createTextNode: (t) => ({textContent: t}),
};
function makeRes(status, body, headers = {}) {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  return {ok: status >= 200 && status < 300, status,
    headers: {get: (k) => (k in headers ? headers[k] : null)},
    text: async () => text, json: async () => JSON.parse(text)};
}
function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return {promise, resolve, reject};
}
const flush = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
function assert(cond, msg) { if (!cond) throw new Error("ASSERT: " + msg); }
let fetchHandler = async (url) => {
  if (url === "/readyz") return makeRes(200, {storage_backend: "offline",
    llm_mode: "mock", embedding_mode: "offline", replay_reference_time: null,
    auth_scheme: "HS256_BEARER_JWT"});
  throw new Error("unexpected fetch " + url);
};
const sandbox = {document: documentStub, console, AbortController, TextDecoder,
  setTimeout, Date, JSON, Object, Promise, Number, String, Array,
  fetch: (url, opts) => fetchHandler(url, opts)};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
const pageScript = require("fs").readFileSync(process.argv[2], "utf8");
const exportsSnippet = `
;globalThis.__api = {login, actIncident, openIncident, loadPending, loadIncident,
  resumeInterrupt, sendStream, abortActiveStream, refreshStreamState,
  renderIncident, restoreDraftFor, saveCurrentDraft, clearOperatorState,
  get jwt() { return jwtToken; }, set jwt(v) { jwtToken = v; },
  get current() { return currentIncident; },
  get pendingOffset() { return pendingOffset; },
  get interruptSessionId() { return interruptSessionId; },
  set interruptSessionId(v) { interruptSessionId = v; },
  get streamNeedsRefresh() { return streamNeedsRefresh; },
  drafts: incidentDrafts};`;
vm.runInContext(pageScript + exportsSnippet, sandbox);
const api = sandbox.__api;
const el = getEl;
function rec(alarmId, version = 1, status = "handling") {
  return {alarm_id: alarmId, device_id: "P-101A", explosion_proof_grade: "Ex d",
    location: "A区", data_freshness: "fresh", telemetry_age_sec: 10,
    status, version, ticket_no: "", citation: "SOP", history: []};
}
(async () => {
  await flush();
  SCENARIO_BODY
  console.log("RESULT:ok");
})().catch((e) => { console.error(e.stack || e); process.exit(1); });
"""


def run_scenario(tmp_path: Path, body: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available for frontend behaviour tests")
    html = INDEX_HTML.read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    script_path = tmp_path / "page.js"
    script_path.write_text(script, encoding="utf-8")
    harness_path = tmp_path / "harness.js"
    harness_path.write_text(HARNESS.replace("SCENARIO_BODY", body), encoding="utf-8")
    proc = subprocess.run(
        [node, str(harness_path), str(script_path)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "RESULT:ok" in proc.stdout


# ---------------------------------------------------------------------------
# 76 / 78 / 100：登录失败清旧 JWT、切换操作员清状态、口令清空
# ---------------------------------------------------------------------------


def test_login_failure_clears_old_jwt_and_passcode(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      let tokenCalls = 0;
      fetchHandler = async (url) => {
        if (url === "/api/v1/auth/token") {
          tokenCalls++;
          return tokenCalls === 1
            ? makeRes(200, {access_token: "jwt-old"})
            : makeRes(401, {message: "口令错误"});
        }
        if (url.startsWith("/api/v1/incidents?")) return makeRes(200, [], {"X-Total-Count": "0"});
        throw new Error("unexpected " + url);
      };
      el("passcode").value = "secret-1";
      await api.login(); await flush();
      assert(api.jwt === "jwt-old", "login success sets jwt");
      assert(el("passcode").value === "", "passcode cleared after login (100)");
      api.renderIncident(rec("ALM-001"));
      el("actNote").value = "旧草稿"; api.saveCurrentDraft();
      el("passcode").value = "wrong";
      await api.login(); await flush();
      assert(api.jwt === "", "login failure clears old jwt (76)");
      assert(api.current === null, "login failure clears incident state");
      assert(Object.keys(api.drafts).length === 0, "login failure clears drafts");
      assert(el("authStatus").textContent.includes("旧令牌已清除"), "status explains clearing");
    """)


def test_operator_switch_clears_all_state(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt-a";
      api.renderIncident(rec("ALM-001"));
      el("actNote").value = "A的草稿"; api.saveCurrentDraft();
      el("queueList").textContent = "旧队列";
      el("streamLog").textContent = "旧日志";
      el("sessionId").value = "sess-a";
      el("interruptBox").style.display = "block";
      el("operatorId").value = "op_zone_b";
      el("operatorId").dispatch("change");
      assert(api.jwt === "", "jwt cleared on operator switch (78)");
      assert(api.current === null, "currentIncident cleared");
      assert(Object.keys(api.drafts).length === 0, "drafts cleared");
      assert(el("actNote").value === "" && el("queueList").textContent === "", "draft/queue UI cleared");
      assert(!el("streamLog").textContent.includes("旧日志"), "log cleared");
      assert(el("sessionId").value !== "sess-a" && el("sessionId").value !== "", "fresh session id");
      assert(el("interruptBox").style.display === "none", "interrupt box hidden");
    """)


# ---------------------------------------------------------------------------
# 77 / 81 / 87 / 88 / 97：actIncident 竞态、note 必填、防重入、错误保留、未选单草稿
# ---------------------------------------------------------------------------


def test_act_slow_response_does_not_overwrite_new_selection(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt";
      const actReq = deferred();
      fetchHandler = async (url) => {
        if (url.includes("/actions")) return actReq.promise;
        if (url.startsWith("/api/v1/incidents?")) return makeRes(200, [], {"X-Total-Count": "0"});
        throw new Error("unexpected " + url);
      };
      api.renderIncident(rec("ALM-A", 1));
      el("actNote").value = "A的核实依据";
      const pending = api.actIncident("submit");
      await flush();
      // 用户在慢响应返回前切到 B 并写草稿
      api.renderIncident(rec("ALM-B", 3));
      el("actNote").value = "B的草稿"; api.saveCurrentDraft();
      actReq.resolve(makeRes(200, rec("ALM-A", 2, "pending_review")));
      await pending; await flush();
      assert(api.current.alarm_id === "ALM-B", "slow response must not overwrite selection (77)");
      assert(el("actNote").value === "B的草稿", "new draft not wiped (77)");
      assert(!("ALM-A" in api.drafts), "submitted draft cleared");
      assert(api.drafts["ALM-B"].note === "B的草稿", "B draft kept");
    """)


def test_act_note_required_not_fabricated(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt";
      let calls = 0;
      fetchHandler = async () => { calls++; return makeRes(200, {}); };
      api.renderIncident(rec("ALM-A", 1));
      el("actNote").value = "   ";
      await api.actIncident("submit");
      assert(calls === 0, "empty note must not send request (81)");
      assert(el("incNotice").textContent.includes("必填"), "notice says note required");
      el("actNote").value = "真实依据";
      el("actTicket").value = "";
      await api.actIncident("confirm");
      assert(calls === 0, "confirm without ticket must not send");
      assert(el("incNotice").textContent.includes("工单号"), "notice says ticket required");
    """)


def test_open_and_act_reentrancy_guard(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt";
      const openReq = deferred();
      let openCalls = 0;
      fetchHandler = async (url) => {
        if (url === "/api/v1/incidents") { openCalls++; return openReq.promise; }
        if (url.startsWith("/api/v1/incidents?")) return makeRes(200, [], {"X-Total-Count": "0"});
        throw new Error("unexpected " + url);
      };
      const p1 = api.openIncident();
      const p2 = api.openIncident();
      await flush();
      assert(openCalls === 1, "double open sends once (87)");
      assert(el("openBtn").disabled === true, "open button disabled while inflight");
      openReq.resolve(makeRes(201, rec("ALM-A", 1)));
      await Promise.all([p1, p2]); await flush();
      assert(el("openBtn").disabled === false, "open button re-enabled");
    """)


def test_non_json_and_network_errors_keep_old_data(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt";
      api.renderIncident(rec("ALM-A", 1));
      fetchHandler = async () => makeRes(502, "<html>bad gateway</html>");
      await api.openIncident();
      assert(api.current.alarm_id === "ALM-A", "old incident kept on non-JSON error (88)");
      assert(el("incNotice").textContent.includes("非 JSON"), "non-JSON explained");
      assert(el("incNotice").textContent.includes("旧数据"), "stale data labelled");
      fetchHandler = async () => { throw new Error("network down"); };
      await api.loadIncident("ALM-B");
      assert(api.current.alarm_id === "ALM-A", "old incident kept on network error");
      assert(el("incNotice").textContent.includes("旧数据"), "network error labels stale data");
    """)


def test_unselected_draft_preserved(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      el("actNote").value = "未选单时先写的依据";
      el("actTicket").value = "WO-1";
      el("actNote").dispatch("input");
      api.renderIncident(rec("ALM-A", 1));
      assert(el("actNote").value === "", "selected incident shows its own (empty) draft");
      assert(api.drafts["__unselected__"].note === "未选单时先写的依据",
        "unselected draft saved, not overwritten (97)");
      api.restoreDraftFor(null);
      assert(el("actNote").value === "未选单时先写的依据", "unselected draft restorable");
      assert(el("actTicket").value === "WO-1", "unselected ticket restorable");
    """)


# ---------------------------------------------------------------------------
# 79 / 80 / 89：loadPending 序号、resume 捕获会话、SSE 中止语义
# ---------------------------------------------------------------------------


def test_load_pending_seq_abort_and_offset_commit(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt";
      const first = deferred();
      const signals = [];
      let calls = 0;
      fetchHandler = async (url, opts) => {
        calls++; signals.push(opts && opts.signal);
        if (calls === 1) return first.promise;
        return makeRes(200, [{alarm_id: "ALM-1", device_id: "P-101A",
          fault_code: "F1", status: "handling", version: 1}],
          {"X-Total-Count": "1", "X-Has-More": "false"});
      };
      const p1 = api.loadPending(10);
      const p2 = api.loadPending(0);
      await p2; await flush();
      assert(signals[0].aborted === true, "previous pending request aborted (79)");
      assert(api.pendingOffset === 0, "offset committed from latest success");
      assert(el("queueList").children.length === 1, "latest queue rendered");
      first.resolve(makeRes(200, [], {"X-Total-Count": "99"}));
      await p1; await flush();
      assert(api.pendingOffset === 0, "stale response does not move offset");
      assert(el("queueList").children.length === 1, "stale response does not overwrite queue");
      // 失败不提交 offset、保留旧队列
      fetchHandler = async () => makeRes(500, {message: "boom"});
      await api.loadPending(10); await flush();
      assert(api.pendingOffset === 0, "failed load does not commit offset (79)");
      assert(el("queueList").children.length === 1, "old queue kept on failure");
      assert(el("queueSummary").textContent.includes("旧数据"), "stale queue labelled");
    """)


def test_resume_uses_captured_session_and_hides_only_own_interrupt(tmp_path: Path) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt";
      api.interruptSessionId = "sess-original";
      el("sessionId").value = "sess-edited-later";
      el("ticketNo").value = "WO-9";
      el("interruptBox").style.display = "block";
      const req = deferred();
      let body = null, calls = 0;
      fetchHandler = async (url, opts) => { calls++; body = JSON.parse(opts.body); return req.promise; };
      const p1 = api.resumeInterrupt();
      const p2 = api.resumeInterrupt();
      await flush();
      assert(calls === 1, "resume reentrancy guard (87)");
      assert(body.session_id === "sess-original", "captured session used, not edited input (80)");
      assert(el("resumeBtn").disabled === true, "resume button disabled while inflight");
      // 期间新中断产生，旧回执成功不得误藏新中断框
      api.interruptSessionId = "sess-new";
      req.resolve(makeRes(200, {answer: "已登记"}));
      await Promise.all([p1, p2]); await flush();
      assert(el("interruptBox").style.display === "block", "new interrupt not hidden by old resume (80)");
      assert(el("resumeBtn").disabled === false, "resume button re-enabled");
    """)


def test_sse_abort_warns_may_be_persisted_and_blocks_resend_until_refresh(
    tmp_path: Path,
) -> None:
    run_scenario(tmp_path, r"""
      api.jwt = "jwt";
      fetchHandler = async (url, opts) => {
        if (url === "/api/v1/chat/stream") {
          return new Promise((resolve, reject) => {
            opts.signal.addEventListener("abort", () => {
              const e = new Error("aborted"); e.name = "AbortError"; reject(e);
            });
          });
        }
        if (url === "/readyz") return makeRes(200, {storage_backend: "offline",
          llm_mode: "mock", embedding_mode: "offline", replay_reference_time: null,
          auth_scheme: "HS256_BEARER_JWT"});
        if (url.startsWith("/api/v1/incidents?")) return makeRes(200, [], {"X-Total-Count": "0"});
        throw new Error("unexpected " + url);
      };
      el("message").value = "远程停泵 P-101A";
      const p = api.sendStream();
      await flush();
      api.abortActiveStream();
      await p; await flush();
      assert(el("streamLog").textContent.includes("可能已处理并落盘"),
        "abort warns server may have persisted (89)");
      assert(api.streamNeedsRefresh === true, "needs refresh flag set");
      assert(el("sendBtn").disabled === true, "resend blocked until refresh");
      assert(el("refreshStreamBtn").disabled === false, "refresh button enabled");
      await api.sendStream();
      assert(el("streamLog").textContent.includes("刷新"), "blocked resend explains refresh");
      await api.refreshStreamState(); await flush();
      assert(api.streamNeedsRefresh === false, "refresh clears flag");
      assert(el("sendBtn").disabled === false, "resend allowed after refresh");
    """)


def test_passcode_autocomplete_attribute() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="passcode" type="password" autocomplete="current-password"' in html


# ---------------------------------------------------------------------------
# 82 / 83 / 84 / 90 / 91 / 98：Compose、守卫脚本、SQL、Makefile
# ---------------------------------------------------------------------------


def test_compose_host_endpoint_seed_tolerance_and_env_passthrough() -> None:
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "http://host.docker.internal:8000/v1" in compose  # 82 默认宿主机端点
    assert compose.count("host.docker.internal:host-gateway") >= 2  # api+seed extra_hosts
    assert "SEED_STRICT" in compose and "api 将使用已有卷数据" in compose  # 83 容错
    assert "ALTER ROLE alarm_reader" in compose  # 84 密码变更说明
    for key in (  # 90/91 环境透传
        "ADMIN_DEMO_PASSCODE", "OPERATOR_PASSCODES_JSON", "LLM_TIMEOUT_SECONDS",
        "EMBEDDING_MODEL_PATH", "EMBEDDING_DIM", "AUTH_TOKEN_TTL_SECONDS",
        "SESSION_TTL_SECONDS", "MAX_SESSIONS", "PROMPT_VERSION", "SOP_TOP_K",
        "CHAT_MAX_CONCURRENCY", "INSTALL_BGE", "BGE_MODEL_HOST_PATH",
    ):
        assert key in compose, key
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "INSTALL_BGE" in dockerfile and "sentence-transformers" in dockerfile  # 91
    assert "DATA_DIR=/app/data" in dockerfile  # 85 部署缓解
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "docker compose up -d --build" in makefile  # 98


def test_petro_guard_script_behaviour(tmp_path: Path) -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    match = re.search(r"<<'GUARD_EOF'\n(.*?)\nGUARD_EOF", dockerfile, re.S)
    assert match, "guard script present in Dockerfile"
    guard = tmp_path / "petro-guard"
    guard.write_text(match.group(1), encoding="utf-8")

    def run(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["sh", str(guard)], capture_output=True, text=True,
            env={**os.environ, **env}, timeout=30,
        )

    bad = run({"LLM_MODE": "openai", "LLM_BASE_URL": "http://127.0.0.1:8000/v1",
               "EMBEDDING_MODE": "offline"})
    assert bad.returncode == 78 and "host.docker.internal" in bad.stderr  # 82 不静默降级
    good = run({"LLM_MODE": "openai",
                "LLM_BASE_URL": "http://host.docker.internal:8000/v1",
                "EMBEDDING_MODE": "offline"})
    assert good.returncode == 0
    bge = run({"LLM_MODE": "mock", "EMBEDDING_MODE": "local_bge",
               "EMBEDDING_MODEL_PATH": str(tmp_path / "no-model")})
    assert bge.returncode == 78 and "local_bge" in bge.stderr  # 91 明确报错


def test_reader_sql_idempotent() -> None:
    sql = (PROJECT_ROOT / "sql" / "02-reader.sql").read_text(encoding="utf-8")
    assert "DO $$" in sql and "pg_roles" in sql  # 84 幂等 DO 块
    assert "ALTER ROLE alarm_reader LOGIN PASSWORD" in sql
    assert not re.search(r"^CREATE ROLE", sql, re.M), "no bare non-idempotent CREATE ROLE"


# ---------------------------------------------------------------------------
# 92 / 93 / 94 / 95 / 100：env 示例、依赖上限、wheel 内容、隔离、版本
# ---------------------------------------------------------------------------


def test_env_example_zero_secret_startable() -> None:
    text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    active = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in text.splitlines()
        if line and not line.startswith("#") and "=" in line
    }
    assert active["STORAGE_BACKEND"] == "offline"
    assert active["LLM_MODE"] == "mock"
    assert active["EMBEDDING_MODE"] == "offline"
    assert active["EMBEDDING_DIM"] == "128"
    assert active["DEMO_OPERATOR_PASSCODE"]  # 占位可登录演示
    assert not any(v.startswith("D:/") for v in active.values()), "Windows 路径仅注释"
    from petro_alarm_agent.config import Settings

    cfg = Settings(_env_file=str(PROJECT_ROOT / ".env.example"))
    assert cfg.storage_backend == "offline" and cfg.llm_mode == "mock"
    assert cfg.embedding_mode == "offline"


def test_pyproject_bounds_aligned_with_requirements_and_version() -> None:
    data = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == "0.2.0"  # 100 与 app.py 对齐
    app_py = (PROJECT_ROOT / "src" / "petro_alarm_agent" / "api" / "app.py").read_text(
        encoding="utf-8"
    )
    assert 'version="0.2.0"' in app_py

    def norm(spec: str) -> str:
        return re.sub(r"\s+", "", spec).lower()

    deps = {norm(d) for d in data["project"]["dependencies"]}
    req_lines = {
        norm(line)
        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("-")
    }
    assert deps == req_lines, f"pyproject/requirements 不一致: {deps ^ req_lines}"  # 93
    assert all("<" in d for d in deps), "每项依赖都有上限"
    dev = {norm(d) for d in data["project"]["optional-dependencies"]["dev"]}
    assert any(d.startswith("setuptools") for d in dev)  # 94 dev 声明 setuptools
    assert all("<" in d for d in dev)
    bge = data["project"]["optional-dependencies"]["embedding-bge"]
    assert all("<" in d for d in bge)


def test_wheel_content_matches_source(tmp_path: Path) -> None:
    """94：临时目录构建 wheel 并逐字节比对内容，不只查文件名。"""
    from setuptools import build_meta

    tree = tmp_path / "tree"
    tree.mkdir()
    shutil.copy(PROJECT_ROOT / "pyproject.toml", tree)
    shutil.copy(PROJECT_ROOT / "README.md", tree)
    shutil.copytree(PROJECT_ROOT / "src", tree / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    dist = tmp_path / "dist"
    dist.mkdir()
    cwd = os.getcwd()
    try:
        os.chdir(tree)
        whl_name = build_meta.build_wheel(str(dist))
    finally:
        os.chdir(cwd)
    assert whl_name.startswith("petro_alarm_agent-0.2.0-")
    pairs = {
        "petro_alarm_agent/api/static/index.html": INDEX_HTML,
        "petro_alarm_agent/resources/prompts/v2_final.json":
            PROJECT_ROOT / "src" / "petro_alarm_agent" / "resources" / "prompts" / "v2_final.json",
        "petro_alarm_agent/resources/schemas/tool_calls.schema.json":
            PROJECT_ROOT / "src" / "petro_alarm_agent" / "resources" / "schemas"
            / "tool_calls.schema.json",
    }
    with zipfile.ZipFile(dist / whl_name) as zf:
        for arcname, source in pairs.items():
            assert zf.read(arcname) == source.read_bytes(), arcname
        metadata = next(
            zf.read(n).decode("utf-8") for n in zf.namelist() if n.endswith("METADATA")
        )
    assert "Version: 0.2.0" in metadata
    assert all("<" in line for line in metadata.splitlines()
               if line.startswith("Requires-Dist:") and "extra ==" not in line)


def test_conftest_isolates_developer_env_and_data() -> None:
    """95：cwd 在隔离 tmp（读不到开发者 .env），数据目录指向隔离 tmp。"""
    assert Path.cwd() != PROJECT_ROOT
    assert not (Path.cwd() / ".env").exists()
    assert "LLM_MODE" not in os.environ and "DATABASE_URL" not in os.environ
    from petro_alarm_agent.config import Settings

    cfg = Settings()
    assert str(cfg.data_dir).startswith(str(Path.cwd()))
    assert str(cfg.offline_db_path).startswith(str(Path.cwd()))


# ---------------------------------------------------------------------------
# 96：SOP 语料节选标注、残句删除、哈希可复算
# ---------------------------------------------------------------------------


def test_sops_excerpt_and_recomputable_hash() -> None:
    sops = json.loads((PROJECT_ROOT / "data" / "sops.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (PROJECT_ROOT / "data" / "public_sops_sources.json").read_text(encoding="utf-8")
    )
    assert manifest["documents_count"] == len(sops) == len(manifest["sources"])
    by_id = {item["doc_id"]: item for item in sops}
    assert len(by_id) == len(sops), "doc_id 唯一"
    for item in sops:
        assert "【公开工程原理节选】" in item["content"], item["doc_id"]
        excerpt = item["content"].split("【现场只读核查要点】")[0]
        excerpt = excerpt.replace("【公开工程原理节选】", "")
        assert len(excerpt) < 281, f"{item['doc_id']} 仍有硬截断残句"
        assert excerpt.rstrip().endswith(("。", "！", "？", "）", ")")), item["doc_id"]
    for source in manifest["sources"]:
        assert "extract_sha256" not in source, "不可核哈希已移除"
        content = by_id[source["doc_id"]]["content"]
        assert source["content_sha256"] == hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest(), source["doc_id"]
        assert f"rev.{source['revid']}" in by_id[source["doc_id"]]["citation"]
    assert "content_sha256" in manifest["hash_definition"]
