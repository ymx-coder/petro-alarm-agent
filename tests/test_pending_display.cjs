/* Run with node --test tests/test_pending_display.cjs. No network is used. */
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const html = fs.readFileSync(path.join(__dirname, "../src/petro_alarm_agent/api/static/index.html"), "utf8");
const code = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function makeUi() {
  const elements = new Map();
  const requests = [];
  const createElement = () => ({
    textContent: "", value: "", disabled: false, appendChild() {}, addEventListener() {}, style: {}
  });
  const get = id => {
    if (!elements.has(id)) elements.set(id, createElement());
    return elements.get(id);
  };
  const sandbox = vm.createContext({
    AbortController,
    document: { getElementById: get, createElement, createTextNode: text => ({ text }) },
    fetch: url => {
      if (url === "/readyz") return Promise.resolve({ json: async () => ({}) });
      return new Promise((resolve, reject) => requests.push({ url, resolve, reject }));
    }
  });
  vm.runInContext(code, sandbox);
  vm.runInContext('jwtToken = "synthetic-local-ui"', sandbox);
  return { get, requests, run: js => vm.runInContext(js, sandbox) };
}

function response(items, total) {
  return { ok: true, text: async () => JSON.stringify(items), json: async () => items, headers: {
    get: name => name === "X-Total-Count" ? String(total) : null
  }};
}
const row = id => ({ alarm_id: id, device_id: "TEST", fault_code: "TEST", status: "pending", version: 1 });

test("only the latest page response changes the visible queue", async () => {
  const ui = makeUi();
  const first = ui.run("loadPending(0)");
  const second = ui.run("loadPending(10)");
  ui.requests[1].resolve(response([row("B")], 11));
  await second;
  ui.requests[0].resolve(response([row("A")], 11));
  await first;
  assert.equal(ui.run("pendingOffset"), 10);
  assert.match(ui.get("queueSummary").textContent, /11-11/);
  assert.equal(ui.get("nextPageBtn").disabled, true);
});

test("network failure leaves an explicit queue error", async () => {
  const ui = makeUi();
  const pending = ui.run("loadPending(0)");
  ui.requests[0].reject(new Error("mock connection failure"));
  await pending;
  assert.match(ui.get("queueSummary").textContent, /队列刷新异常/);
});

test("empty obsolete page jumps directly to the last available page", async () => {
  const ui = makeUi();
  const pending = ui.run("loadPending(60)");
  ui.requests[0].resolve(response([], 11));
  await new Promise(setImmediate);
  assert.match(ui.requests[1].url, /offset=10$/);
  ui.requests[1].resolve(response([row("B")], 11));
  await pending;
  assert.match(ui.get("queueSummary").textContent, /11-11/);
});
