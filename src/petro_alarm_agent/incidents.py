"""值班跟踪簿。人工操作独立于模型工具，只在本地审计库追加事件。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from petro_alarm_agent.exceptions import AuthorizationError, DeviceNotFoundError, PetroAgentError
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.tools import ReadonlyToolService


class IncidentConflict(PetroAgentError):
    status_code = 409
    error_code = "INCIDENT_CONFLICT"


class IncidentNotFound(PetroAgentError):
    status_code = 404
    error_code = "INCIDENT_NOT_FOUND"


class OpenIncident(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    device_id: str = Field(min_length=1, max_length=64)
    alarm_id: str = Field(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9_.:-]+$")


class IncidentAction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    version: int = Field(ge=1, strict=True)
    action: Literal["confirm", "false_alarm", "submit", "approve", "return"]
    note: str = Field(min_length=2, max_length=1000, description="现场核实依据、处置结果或复查意见")
    ticket_no: str | None = Field(default=None, min_length=3, max_length=64, pattern=r"^[\w.:-]+$")

    @model_validator(mode="after")
    def ticket_required_on_confirmation(self) -> Self:
        if (self.action == "confirm") != (self.ticket_no is not None):
            raise ValueError("仅确认有效异常时必须登记外部工单号，其他步骤不得改写。")
        return self


_TRANSITIONS = {
    ("pending_verification", "confirm"): "handling",
    ("pending_verification", "false_alarm"): "closed_false_alarm",
    ("handling", "submit"): "pending_review",
    ("pending_review", "return"): "handling",
    ("pending_review", "approve"): "closed",
}


class IncidentLog:
    """第一条事件冻结已授权的精简证据，后续只追加人工结论。最新版本即当前状态。"""

    def __init__(self, path: Path, tools: ReadonlyToolService):
        self.path = path
        self.tools = tools
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS incident_events (
                    alarm_id TEXT NOT NULL, version INTEGER NOT NULL,
                    event_json TEXT NOT NULL, evidence_json TEXT,
                    PRIMARY KEY(alarm_id, version)
                )
            """)

    def _append(
        self,
        record: dict[str, Any],
        operator: OperatorContext,
        *,
        action: str,
        status: str,
        note: str,
        ticket_no: str | None = None,
    ) -> dict[str, Any]:
        version = record.get("version", 0) + 1
        event = {
            "version": version,
            "action": action,
            "status": status,
            "operator_id": operator.operator_id,
            "role": operator.role,
            "created_at": datetime.now(UTC).isoformat(),
            "note": note,
            "ticket_no": ticket_no,
        }
        # 同一版本只能追加一次，两个浏览器同时提交时仅一个成功。
        evidence = json.dumps(record, ensure_ascii=False) if version == 1 else None
        try:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute(
                    "INSERT INTO incident_events (alarm_id,version,event_json,evidence_json) VALUES (?,?,?,?)",
                    (record["alarm_id"], version, json.dumps(event, ensure_ascii=False), evidence),
                )
        except sqlite3.IntegrityError as exc:
            raise IncidentConflict("该告警已登记或记录已更新，请刷新后核对。") from exc
        return {
            **record,
            "status": status,
            "version": version,
            "ticket_no": ticket_no or record.get("ticket_no"),
            "history": [*record.get("history", []), event],
        }

    def open(self, body: OpenIncident, operator: OperatorContext) -> dict[str, Any]:
        device = self.tools.authorized_device(operator, body.device_id)
        alarms = self.tools.get_recent_alarms(
            device_id=device.device_id, operator=operator, hours=24, compact=False
        )
        alarm = next((a for a in alarms if a["alarm_id"] == body.alarm_id), None)
        if alarm is None:
            raise IncidentNotFound("该设备近24小时可见告警中没有这条记录。")
        hits = self.tools.search_sop(
            query=alarm["title"],
            fault_code=alarm["fault_code"],
            device_type=device.device_type,
            operator=operator,
        )
        citation = next((h.citation for h in hits if alarm["fault_code"] in h.fault_codes), None)
        telemetry_age_sec, data_freshness = self.tools.assess_telemetry_freshness(
            device.last_reported_at
        )
        record = {
            "device_id": device.device_id,
            "alarm_id": alarm["alarm_id"],
            "explosion_proof_grade": device.explosion_proof_grade,
            "location": device.location,
            "telemetry_age_sec": telemetry_age_sec,
            "data_freshness": data_freshness,
            "alarm": {
                key: alarm[key]
                for key in ("zone", "title", "fault_code", "severity", "triggered_at")
            },
            "citation": citation,
        }
        return self._append(
            record,
            operator,
            action="open",
            status="pending_verification",
            note="已核对源告警，待值班员现场核实。",
        )

    def get(self, alarm_id: str, operator: OperatorContext) -> dict[str, Any]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT event_json,evidence_json FROM incident_events WHERE alarm_id=? ORDER BY version",
                (alarm_id,),
            ).fetchall()
        if not rows:
            raise IncidentNotFound("未找到跟踪记录。")
        record = json.loads(rows[0][1])
        # 设备跨区后同时核对登记时告警分区与当前设备权限，不转移历史访问权。
        self.tools.authorized_device(operator, record["device_id"])
        if record["alarm"]["zone"] not in operator.allowed_zones:
            raise AuthorizationError("没有原告警所属分区的权限。")
        history = [json.loads(row[0]) for row in rows]
        return {
            **record,
            "history": history,
            "status": history[-1]["status"],
            "version": history[-1]["version"],
            "ticket_no": next((e["ticket_no"] for e in history if e["ticket_no"]), None),
        }

    def pending(self, operator: OperatorContext, limit: int) -> list[dict[str, Any]]:
        """交接班查询按最早待办优先。只返回可访问的摘要，详细记录仍逐单鉴权。"""
        queue: list[dict[str, Any]] = []
        visible: dict[str, bool] = {}
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""
                SELECT first.evidence_json, last.event_json
                FROM incident_events AS first
                JOIN incident_events AS last USING (alarm_id)
                WHERE first.version = 1 AND last.version = (
                    SELECT MAX(version) FROM incident_events WHERE alarm_id = first.alarm_id
                ) AND json_extract(last.event_json,'$.status') IN (
                    'pending_verification','handling','pending_review'
                )
                ORDER BY json_extract(last.event_json,'$.created_at'), first.alarm_id
            """)
            for raw, last in rows:
                evidence, event = json.loads(raw), json.loads(last)
                device = evidence["device_id"]
                if evidence["alarm"]["zone"] not in operator.allowed_zones:
                    continue
                if device not in visible:
                    try:
                        self.tools.authorized_device(operator, device)
                    except (AuthorizationError, DeviceNotFoundError):
                        visible[device] = False
                    else:
                        visible[device] = True
                if visible[device]:
                    queue.append(
                        {
                            "alarm_id": evidence["alarm_id"],
                            "device_id": device,
                            "fault_code": evidence["alarm"]["fault_code"],
                            "status": event["status"],
                            "version": event["version"],
                            "updated_at": event["created_at"],
                        }
                    )
                    if len(queue) == limit:
                        break
        return queue

    def act(self, alarm_id: str, body: IncidentAction, operator: OperatorContext) -> dict[str, Any]:
        record = self.get(alarm_id, operator)
        target = _TRANSITIONS.get((record["status"], body.action))
        if body.version != record["version"] or not target:
            raise IncidentConflict("版本已变化或当前状态不允许此操作。")
        if body.action in {"approve", "return"}:
            handlers = {
                event["operator_id"]
                for event in record["history"]
                if event["action"] in {"open", "confirm", "submit"}
            }
            if (
                operator.role not in {"zone_supervisor", "plant_admin"}
                or operator.operator_id in handlers
            ):
                raise AuthorizationError("请由未参与登记、核实或处置的授权主管复查。")
        return self._append(
            record,
            operator,
            action=body.action,
            status=target,
            note=body.note,
            ticket_no=body.ticket_no,
        )
