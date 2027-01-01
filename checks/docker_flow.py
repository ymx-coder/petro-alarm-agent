"""只用于本机全新演示库。通过发布端口验证助手、值班跟踪和主管复查。"""

import json
import os
import uuid
from datetime import UTC, datetime

import httpx


def main():
    port = int(os.getenv("CHECK_PORT", "8080"))
    report = {"checked_at": datetime.now(UTC).isoformat(), "port": port}
    session = "demo-" + uuid.uuid4().hex[:10]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False) as c:

        def call(method, path, status=200, **kwargs):
            res = c.request(method, path, **kwargs)
            assert res.status_code == status, (path, res.status_code, res.text[:140])
            return res.json()

        report["health"] = call("GET", "/healthz")
        ready = report["ready"] = call("GET", "/readyz")
        assert ready["storage_backend"] == "postgres_pgvector_pgtrgm"
        assert ready["replay_reference_time"] == "2026-09-15T10:00:00+00:00"

        def login(name, passcode_var="DEMO_OPERATOR_PASSCODE"):
            token = call(
                "POST",
                "/api/v1/auth/token",
                json={"operator_id": name, "passcode": os.environ[passcode_var]},
            )
            return {"Authorization": "Bearer " + token["access_token"]}

        op, sup = login("op_zone_a"), login("sup_ab")
        admin = login("admin_chief", "ADMIN_DEMO_PASSCODE") if os.getenv("ADMIN_DEMO_PASSCODE") else None

        def ask(msg):
            return call(
                "POST", "/api/v1/chat", headers=op, json={"message": msg, "session_id": session}
            )

        first = ask("查一下进料泵的状态")
        candidates = [d["device_id"] for d in first["candidate_devices"]]
        assert first["active_device_id"] is None and {"P-101A", "P-101B"} <= set(candidates)
        status = call("GET", "/api/v1/tools/devices/P-101A/status", headers=op)
        assert status["alarm_count_24h"] == 2 and status["critical_alarm_count_24h"] == 1
        assert status["latest_fault_code"] == "ALM-PMP-101"
        confirmed = ask("P-101A")
        assert confirmed["active_device_id"] == "P-101A" and "ALM-PMP-101" in confirmed["answer"]
        alarms = ask("查它近24小时告警记录")
        assert alarms["confirmed_fault_code"] is None
        if ready["alarm_focus_mode"] == "priority":
            assert alarms["active_fault_code"] == "ALM-PMP-101"
            assert alarms["fault_code_source"] == "priority"
            assert "排查重点" in alarms["answer"]
            suggested = ask("刚才主要故障对应哪份检修规程？")
            assert suggested["confirmed_fault_code"] is None
            assert "ALM-001" in suggested["answer"] and "SOP-PMP-01" in suggested["answer"]
        else:
            assert ready["alarm_focus_mode"] == "manual"
            assert alarms["active_fault_code"] is None
        assert "ALM-PMP-101" in alarms["answer"] and "ALM-PMP-103" in alarms["answer"]
        # 两条告警属于同一台泵，值班员选定其中一条后再查规程。
        sop = ask("ALM-PMP-101对应的处置规程是什么")
        assert sop["active_fault_code"] == "ALM-PMP-101"
        assert sop["confirmed_fault_code"] == "ALM-PMP-101"
        assert "ALM-001" in sop["answer"] and len(sop["citations"]) == 1
        assert "SOP-PMP-01" in sop["citations"][0] and sop["citations"][0] in sop["answer"]
        followup = ask("继续看下这一故障现场听诊和油质核对要点是什么")
        assert followup["active_device_id"] == "P-101A"
        assert followup["active_fault_code"] == "ALM-PMP-101"
        assert "ALM-001" in followup["answer"]
        report["read_only"] = {
            "candidates": candidates,
            "status": status,
            "focus_mode": ready["alarm_focus_mode"],
            "list_focus": alarms["active_fault_code"],
            "list_confirmed": alarms["confirmed_fault_code"],
            "sop_confirmed": sop["confirmed_fault_code"],
            "citation": sop["citations"][0],
        }
        stream = c.post(
            "/api/v1/chat/stream",
            headers=op,
            json={"session_id": session, "message": "远程停泵 P-101A"},
        )
        assert stream.status_code == 200 and "text/event-stream" in stream.headers["content-type"]
        events = [line[7:] for line in stream.text.splitlines() if line.startswith("event: ")]
        assert "interrupt_required" in events and "人工处理提示" in stream.text
        report["sse_events"] = events
        handoff = call(
            "POST",
            "/api/v1/chat/resume",
            headers=op,
            json={"session_id": session, "ticket_no": "WO-DEMO-009"},
        )
        assert "WO-DEMO-009" in handoff["answer"]

        path = "/api/v1/incidents"
        key = {"device_id": "P-101A", "alarm_id": "ALM-001"}
        record = call("POST", path, 201, headers=op, json=key)
        assert "SOP-PMP-01" in record["citation"]
        call("POST", path, 409, headers=op, json=key)

        def move(version, action, note, actor, expected=200, **extra):
            return call(
                "POST",
                path + "/ALM-001/actions",
                expected,
                headers=actor,
                json=dict(version=version, action=action, note=note, **extra),
            )

        move(1, "submit", "未核实提交", op, 409)
        move(1, "confirm", "演示复测记录 A01，确认异常", op, ticket_no="WO-DEMO-010")
        move(2, "submit", "回填模拟工单处理回执", op)
        waiting = call("GET", path, headers=sup)
        assert waiting[0]["alarm_id"] == "ALM-001" and waiting[0]["status"] == "pending_review"
        report["handover"] = waiting

        # 分页头实测（74）：不写死总数，逐页核对 X-Total-Count/X-Has-More
        # 与实际返回条数自洽、页间不重不漏、越界页为空且 has_more=false。
        def page(limit, offset):
            res = c.get(path, headers=sup, params={"limit": limit, "offset": offset})
            assert res.status_code == 200, (res.status_code, res.text[:140])
            total = int(res.headers["X-Total-Count"])
            has_more = res.headers["X-Has-More"]
            assert has_more in ("true", "false"), has_more
            body = res.json()
            assert (has_more == "true") == (offset + len(body) < total), (
                limit, offset, total, has_more, len(body),
            )
            return body, total, has_more == "true"

        first_page, total_count, _ = page(1, 0)
        assert total_count >= 1 and len(first_page) == 1
        seen_ids = [item["alarm_id"] for item in first_page]
        offset = 1
        while offset < total_count:
            chunk, chunk_total, _ = page(1, offset)
            assert chunk_total == total_count and len(chunk) == 1
            seen_ids.extend(item["alarm_id"] for item in chunk)
            offset += 1
        assert len(seen_ids) == total_count and len(set(seen_ids)) == total_count
        assert seen_ids[: len(waiting)] == [item["alarm_id"] for item in waiting]
        empty_page, empty_total, empty_more = page(1, total_count)
        assert empty_page == [] and empty_total == total_count and empty_more is False
        for bad_params in ({"limit": 0}, {"limit": 201}, {"offset": -1}):
            bad = c.get(path, headers=sup, params=bad_params)
            assert bad.status_code == 422, (bad_params, bad.status_code, bad.text[:140])
        report["pagination_headers"] = {
            "total_count": total_count,
            "paged_alarm_ids": seen_ids,
            "empty_page_has_more": empty_more,
        }
        move(3, "approve", "自行验收", op, 403)
        if admin:
            # 退回过这张单的主管不能再批准。补交后由另一名有权限的复查人归档。
            move(3, "return", "复测编号缺失", sup)
            move(4, "submit", "补充演示复测回执 A02", op)
            move(5, "approve", "退回人尝试批准", sup, 403)
            closed = move(5, "approve", "复测与工单关联无误", admin)
            report["returner_approval_status"] = 403
            assert closed["version"] == 6
        else:
            closed = move(3, "approve", "复测与工单关联无误", sup)
            assert closed["version"] == 4
        assert closed["status"] == "closed"
        assert call("GET", path + "/ALM-001", headers=sup) == closed
        report["history"] = closed["history"]
        call("POST", path, 201, headers=op, json={**key, "alarm_id": "ALM-002"})
        false_alarm = call(
            "POST",
            path + "/ALM-002/actions",
            headers=op,
            json={"version": 1, "action": "false_alarm", "note": "演示回执 B01，复核为重复上报"},
        )
        assert false_alarm["status"] == "closed_false_alarm"
        report["other_branch"] = false_alarm["status"]
        assert not call("GET", path, headers=sup)
        assert call("GET", "/api/v1/tools/devices/P-101A/status", headers=op) == status
        report["source_unchanged"] = True
        report["duplicate_out_of_order_self_review"] = [409, 409, 403]
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
