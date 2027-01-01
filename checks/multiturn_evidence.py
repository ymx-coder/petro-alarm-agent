"""经本机 HTTP 接口回放原对话，独立核对设备、告警事件与规程出处。"""

import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx

DATA = Path(__file__).resolve().parents[1] / "data"


def read_cases(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def post(client, path, body, headers=None):
    for attempt in range(3):
        result = client.post(path, json=body, headers=headers)
        if result.status_code == 429 and attempt < 2:
            time.sleep(float(result.headers.get("Retry-After", "60")) + 1)
            continue
        result.raise_for_status()
        return result.json()


def replay(client, cases):
    # 服务端只收到原问题和随机会话号。全部请求完成后再读取标准答案评分。
    users = {}
    outputs = []
    for case in cases:
        zone, = case["allowed_zones"]
        if zone not in users:
            token = post(client, "/api/v1/auth/token", {
                "operator_id": "op_" + zone.lower(),
                "passcode": os.environ["DEMO_OPERATOR_PASSCODE"],
            })
            users[zone] = {"Authorization": "Bearer " + token["access_token"]}
        session = uuid.uuid4().hex
        outputs.append([
            post(client, "/api/v1/chat", {"session_id": session, "message": message}, users[zone])
            for message in case["turns"]
        ])
    return outputs


def check(case, turns, alarms, sops):
    device, code = case["expected_device_id"], case["expected_fault_code"]
    # 这组固定回放数据针对每个设备和故障码各有一条目标事件、一份适用规程。
    alarm_id, = [a["alarm_id"] for a in alarms
                 if a["device_id"] == device and a["fault_code"] == code]
    citation, = [s["citation"] for s in sops if code in s["fault_codes"]]
    slots = [
        t["active_device_id"] == device and t["active_fault_code"] == code
        and t["confirmed_fault_code"] is None and not t["interrupted"]
        and t["fault_code_source"] in ("single", "priority")
        for t in turns[1:]
    ]
    evidence = [
        t["selected_tool"] == "search_sop" and t["citations"] == [citation]
        and all(value in t["answer"] for value in (alarm_id, code, citation))
        for t in turns[2:4]
    ]
    status = turns[4]["selected_tool"] == "get_device_status" and slots[3]
    return {
        "session": case["session_id"], "device": device, "fault_code": code,
        "source": turns[1]["fault_code_source"], "alarm_id": alarm_id,
        "sop": citation.split("《")[0], "slots_2_to_5": slots,
        "evidence_3_and_4": evidence, "status_5": status,
        "passed": all(slots) and all(evidence) and status
        and turns[1]["selected_tool"] == "get_recent_alarms",
    }


def main():
    cases = read_cases("multiturn_20")
    if len(cases) != 20 or any(len(case["turns"]) != 5 for case in cases):
        raise ValueError("期望原始的 20 组五轮对话")
    port = int(os.environ.get("CHECK_PORT", 8080))
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=45, trust_env=False) as client:
        ready = client.get("/readyz").raise_for_status().json()
        outputs = replay(client, cases)
    alarms, sops = read_cases("alarms"), read_cases("sops")
    rows = [check(c, t, alarms, sops) for c, t in zip(cases, outputs, strict=True)]
    print(json.dumps({
        "checked_at": datetime.now(UTC).isoformat(), "mode": ready["alarm_focus_mode"],
        "sessions_passed": sum(r["passed"] for r in rows),
        "slots_passed": sum(sum(r["slots_2_to_5"]) for r in rows),
        "evidence_passed": sum(sum(r["evidence_3_and_4"]) for r in rows),
        "status_passed": sum(r["status_5"] for r in rows), "cases": rows,
    }, ensure_ascii=False, indent=2))
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
