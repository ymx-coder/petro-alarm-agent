"""值班跟踪簿。人工操作独立于模型工具，只在本地审计库追加事件。"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from petro_alarm_agent.exceptions import AuthorizationError, DeviceNotFoundError, PetroAgentError
from petro_alarm_agent.schemas import OperatorContext
from petro_alarm_agent.tools import ReadonlyToolService


class IncidentConflict(PetroAgentError):
    status_code = 409
    error_code = "INCIDENT_CONFLICT"


class IncidentNotFound(PetroAgentError):
    status_code = 404
    error_code = "INCIDENT_NOT_FOUND"


class IncidentStorageError(PetroAgentError):
    """跟踪库非锁类故障（磁盘/损坏/缺表等），不得伪装成 409 并发冲突。"""

    status_code = 500
    error_code = "INCIDENT_STORAGE_ERROR"


logger = logging.getLogger("petro_alarm_agent.incidents")


def _normalize_ticket_no(ticket_no: str) -> str:
    """工单号大小写不敏感：统一大写规范化，杜绝 wo-1/WO-1 绕过唯一绑定（51）。"""
    return re.sub(r"[a-z]", lambda m: m.group(0).upper(), ticket_no.strip())


def _map_operational_error(exc: sqlite3.OperationalError, busy_message: str) -> PetroAgentError:
    """仅 locked/busy 是可重试的 409，其余 OperationalError 是 500 存储故障（53）。"""
    code = getattr(exc, "sqlite_errorcode", None)
    text = str(exc).lower()
    if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or "locked" in text or "busy" in text:
        return IncidentConflict(busy_message)
    return IncidentStorageError("值班跟踪库存储故障，请联系管理员核查。")


class OpenIncident(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    device_id: str = Field(min_length=1, max_length=64)
    alarm_id: str = Field(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9_.:-]+$")
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")


class IncidentAction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    version: int = Field(ge=1, strict=True)
    action: Literal["confirm", "false_alarm", "submit", "approve", "return"]
    note: str = Field(min_length=2, max_length=1000, description="现场核实依据、处置结果或复查意见")
    ticket_no: str | None = Field(default=None, min_length=3, max_length=64, pattern=r"^[\w.:-]+$")
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")

    @field_validator("ticket_no", mode="after")
    @classmethod
    def normalize_ticket_no(cls, value: str | None) -> str | None:
        return _normalize_ticket_no(value) if value is not None else None

    @field_validator("ticket_no", mode="after")
    @classmethod
    def ticket_has_alnum(cls, value: str | None) -> str | None:
        if value is not None and not any(ch.isalnum() for ch in value):
            raise ValueError("工单号必须包含字母或数字。")
        return value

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
        try:
            with closing(self._connect()) as db, db:
                db.execute("PRAGMA journal_mode = WAL")
                db.execute("""
                    CREATE TABLE IF NOT EXISTS incident_events (
                        alarm_id TEXT NOT NULL, version INTEGER NOT NULL,
                        event_json TEXT NOT NULL, evidence_json TEXT,
                        PRIMARY KEY(alarm_id, version)
                    )
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS incident_tickets (
                        ticket_no TEXT PRIMARY KEY,
                        alarm_id TEXT NOT NULL UNIQUE
                    )
                """)
                # 兼容既有历史表：按事件时间/告警/版本确定性回填工单唯一索引（52）。
                # 同一规范化工单号绑定多条告警时保留最早一条并告警，绝不静默吞掉。
                existing_tickets = db.execute(
                    """
                    SELECT alarm_id, json_extract(event_json, '$.ticket_no')
                    FROM incident_events
                    WHERE json_extract(event_json, '$.ticket_no') IS NOT NULL
                    ORDER BY json_extract(event_json, '$.created_at') ASC,
                             alarm_id ASC, version ASC
                    """
                ).fetchall()
                for alarm_id, tno in existing_tickets:
                    if not tno:
                        continue
                    normalized = _normalize_ticket_no(str(tno))
                    owner = db.execute(
                        "SELECT alarm_id FROM incident_tickets WHERE UPPER(ticket_no) = ?",
                        (normalized,),
                    ).fetchone()
                    if owner is not None:
                        if str(owner[0]) != str(alarm_id):
                            logger.warning(
                                "历史工单号 %s 重复绑定告警 %s 与 %s，保留先登记者 %s，"
                                "请人工核对重复工单。",
                                normalized, owner[0], alarm_id, owner[0],
                            )
                        continue
                    alarm_owner = db.execute(
                        "SELECT ticket_no FROM incident_tickets WHERE alarm_id = ?",
                        (str(alarm_id),),
                    ).fetchone()
                    if alarm_owner is not None:
                        logger.warning(
                            "告警 %s 历史上绑定多个工单号 %s 与 %s，保留先登记者 %s，"
                            "请人工核对。",
                            alarm_id, alarm_owner[0], normalized, alarm_owner[0],
                        )
                        continue
                    db.execute(
                        "INSERT INTO incident_tickets (ticket_no, alarm_id) VALUES (?, ?)",
                        (normalized, str(alarm_id)),
                    )
        except sqlite3.OperationalError as exc:
            raise _map_operational_error(exc, "值班跟踪库繁忙，请稍后重试。") from exc

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
        except BaseException:
            conn.close()
            raise
        return conn

    def _append(
        self,
        record: dict[str, Any],
        operator: OperatorContext,
        *,
        action: str,
        status: str,
        note: str,
        ticket_no: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        ticket_no = _normalize_ticket_no(ticket_no) if ticket_no is not None else None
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
            "idempotency_key": idempotency_key,
        }
        # 同一版本只能追加一次，同一外部工单号也不得重复绑定到不同告警。
        evidence = json.dumps(record, ensure_ascii=False) if version == 1 else None
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if ticket_no is not None:
                    existing_owner = db.execute(
                        "SELECT alarm_id FROM incident_tickets WHERE UPPER(ticket_no) = ?",
                        (ticket_no,),
                    ).fetchone()
                    if existing_owner is not None and existing_owner[0] != record["alarm_id"]:
                        raise IncidentConflict("该外部工单号已绑定其他告警，不得重复复用。")
                    db.execute(
                        "INSERT INTO incident_tickets (ticket_no, alarm_id) VALUES (?, ?)",
                        (ticket_no, record["alarm_id"]),
                    )
                db.execute(
                    "INSERT INTO incident_events (alarm_id,version,event_json,evidence_json) VALUES (?,?,?,?)",
                    (record["alarm_id"], version, json.dumps(event, ensure_ascii=False), evidence),
                )
        except IncidentConflict:
            raise
        except sqlite3.IntegrityError as exc:
            raise IncidentConflict("该告警已登记、工单号已被占用或记录已更新，请刷新后核对。") from exc
        except sqlite3.OperationalError as exc:
            raise _map_operational_error(
                exc, "值班跟踪库存在并发写入锁冲突，请稍后重试。"
            ) from exc
        return {
            **record,
            "status": status,
            "version": version,
            "ticket_no": ticket_no or record.get("ticket_no"),
            "history": [*record.get("history", []), event],
        }

    def open(self, body: OpenIncident, operator: OperatorContext) -> dict[str, Any]:
        device = self.tools.authorized_device(operator, body.device_id)
        # 鉴权通过后优先检查是否已登记，即使源告警已滑出近 24h 窗口也返回 409 而非 404
        try:
            with closing(self._connect()) as db:
                existing = db.execute(
                    "SELECT evidence_json FROM incident_events WHERE alarm_id = ? AND version = 1",
                    (body.alarm_id,),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            raise _map_operational_error(exc, "值班跟踪库繁忙，请稍后重试。") from exc
        if existing is not None:
            try:
                existing_evidence = json.loads(existing[0])
            except (TypeError, ValueError):
                existing_evidence = {}
            if str(existing_evidence.get("device_id", "")).upper() == device.device_id.upper():
                if body.idempotency_key and existing_evidence.get("idempotency_key") == body.idempotency_key:
                    return self.get(body.alarm_id, operator)
                raise IncidentConflict("该告警已登记，请勿重复创建跟踪记录。")

        alarms = self.tools.get_recent_alarms(
            device_id=device.device_id, operator=operator, hours=24, compact=False
        )
        alarm = next((a for a in alarms if a["alarm_id"] == body.alarm_id), None)
        if alarm is None:
            raise IncidentNotFound("该设备近24小时可见告警中没有这条记录。")
        safe_title = re.sub(r"[\x00-\x1f\x7f]", " ", str(alarm.get("title") or ""))[:200].strip()
        hits = self.tools.search_sop(
            query=safe_title or str(alarm.get("fault_code") or "告警"),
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
            "idempotency_key": body.idempotency_key,
        }
        try:
            return self._append(
                record,
                operator,
                action="open",
                status="pending_verification",
                note="已核对源告警，待值班员现场核实。",
                idempotency_key=body.idempotency_key,
            )
        except IncidentConflict as exc:
            if body.idempotency_key and isinstance(exc.__cause__, sqlite3.IntegrityError):
                latest = self.get(body.alarm_id, operator)
                first_op = latest["history"][0].get("operator_id") if latest.get("history") else None
                if (
                    latest.get("idempotency_key") == body.idempotency_key
                    and str(latest.get("device_id", "")).upper() == device.device_id.upper()
                    and first_op == operator.operator_id
                ):
                    return latest
                if latest.get("idempotency_key") == body.idempotency_key:
                    raise IncidentConflict("幂等键已用于不同参数的跟踪单登记，请核对后重试。") from exc
            raise

    def get(self, alarm_id: str, operator: OperatorContext) -> dict[str, Any]:
        try:
            with closing(self._connect()) as db:
                rows = db.execute(
                    "SELECT event_json,evidence_json FROM incident_events WHERE alarm_id=? ORDER BY version",
                    (alarm_id,),
                ).fetchall()
        except sqlite3.OperationalError as exc:
            raise _map_operational_error(exc, "值班跟踪库繁忙，请稍后重试。") from exc
        if not rows:
            raise IncidentNotFound("未找到跟踪记录。")
        try:
            record = json.loads(rows[0][1])
            history = [json.loads(row[0]) for row in rows]
        except (TypeError, ValueError, KeyError) as exc:
            raise IncidentStorageError("跟踪记录数据损坏，请联系管理员核查。") from exc
        if not isinstance(record, dict) or record.get("alarm", {}).get("zone") not in operator.allowed_zones:
            raise AuthorizationError("没有原告警所属分区的权限。")
        with contextlib.suppress(DeviceNotFoundError):
            self.tools.authorized_device(operator, record["device_id"])
        for event in history:
            if event.get("ticket_no"):
                event["ticket_no"] = _normalize_ticket_no(str(event["ticket_no"]))
        return {
            **record,
            "history": history,
            "status": history[-1]["status"],
            "version": history[-1]["version"],
            "ticket_no": next((e["ticket_no"] for e in history if e["ticket_no"]), None),
        }

    def pending_page(
        self,
        operator: OperatorContext,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """先完整拉取 SQLite 待办摘要并关闭连接，再做外部权限过滤与稳定分页。"""
        try:
            with closing(self._connect()) as db:
                raw_rows = db.execute("""
                    SELECT first.evidence_json, last.event_json
                    FROM incident_events AS first
                    JOIN incident_events AS last USING (alarm_id)
                    WHERE first.version = 1 AND last.version = (
                        SELECT MAX(version) FROM incident_events WHERE alarm_id = first.alarm_id
                    ) AND json_extract(last.event_json,'$.status') IN (
                        'pending_verification','handling','pending_review'
                    )
                    ORDER BY json_extract(first.event_json,'$.created_at') ASC, first.alarm_id ASC
                """).fetchall()
        except sqlite3.OperationalError as exc:
            raise _map_operational_error(exc, "值班跟踪库繁忙，请稍后重试。") from exc

        visible: dict[str, bool] = {}
        authorized_items: list[dict[str, Any]] = []
        for raw, last in raw_rows:
            try:
                evidence, event = json.loads(raw), json.loads(last)
                device = evidence["device_id"]
                _zone = evidence["alarm"]["zone"]
                _alarm = evidence["alarm_id"]
            except (TypeError, ValueError, KeyError):
                logger.warning("跳过损坏的跟踪记录行")
                continue
            if evidence["alarm"]["zone"] not in operator.allowed_zones:
                continue
            if device not in visible:
                try:
                    self.tools.authorized_device(operator, device)
                except AuthorizationError:
                    visible[device] = False
                except DeviceNotFoundError:
                    # 与 get() 保持一致：已过原告警分区检查，下线设备待办不隐身
                    visible[device] = True
                else:
                    visible[device] = True
            if visible[device]:
                authorized_items.append(
                    {
                        "alarm_id": evidence["alarm_id"],
                        "device_id": device,
                        "fault_code": evidence["alarm"]["fault_code"],
                        "status": event["status"],
                        "version": event["version"],
                        "updated_at": event["created_at"],
                    }
                )

        total = len(authorized_items)
        safe_offset = max(0, offset)
        safe_limit = max(1, limit)
        page = authorized_items[safe_offset : safe_offset + safe_limit]
        has_more = (safe_offset + len(page)) < total
        return page, total, has_more

    def pending(
        self, operator: OperatorContext, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        """交接班查询按最早待办优先。只返回可访问的摘要，详细记录仍逐单鉴权。"""
        page, _, _ = self.pending_page(operator, limit=limit, offset=offset)
        return page

    @staticmethod
    def _match_act_idempotency(
        record: dict[str, Any], body: IncidentAction, operator: OperatorContext
    ) -> dict[str, Any] | None:
        if not body.idempotency_key or not record.get("history"):
            return None
        last = record["history"][-1]
        if last.get("idempotency_key") == body.idempotency_key:
            if (
                last.get("action") == body.action
                and last.get("operator_id") == operator.operator_id
                and body.version == record["version"] - 1
                and body.note == last.get("note")
                and body.ticket_no == last.get("ticket_no")
            ):
                return record
            raise IncidentConflict("幂等键已用于不同参数或版本的操作，请核对后重试。")
        if any(e.get("idempotency_key") == body.idempotency_key for e in record["history"][:-1]):
            raise IncidentConflict("该幂等键已被更早版本使用，请核对后重试。")
        return None

    def act(self, alarm_id: str, body: IncidentAction, operator: OperatorContext) -> dict[str, Any]:
        record = self.get(alarm_id, operator)
        matched = self._match_act_idempotency(record, body, operator)
        if matched is not None:
            return matched
        target = _TRANSITIONS.get((record["status"], body.action))
        if body.version != record["version"] or not target:
            raise IncidentConflict("版本已变化或当前状态不允许此操作。")
        if body.action in {"approve", "return"}:
            excluded = {"open", "confirm", "submit"} | ({"return"} if body.action == "approve" else set())
            handlers = {
                event["operator_id"]
                for event in record["history"]
                if event["action"] in excluded
            }
            if (
                operator.role not in {"zone_supervisor", "plant_admin"}
                or operator.operator_id in handlers
            ):
                raise AuthorizationError("请由未参与登记、核实或处置的授权主管复查。")
        try:
            return self._append(
                record,
                operator,
                action=body.action,
                status=target,
                note=body.note,
                ticket_no=body.ticket_no,
                idempotency_key=body.idempotency_key,
            )
        except IncidentConflict as exc:
            if body.idempotency_key and isinstance(exc.__cause__, sqlite3.IntegrityError):
                latest = self.get(alarm_id, operator)
                matched = self._match_act_idempotency(latest, body, operator)
                if matched is not None:
                    return matched
            raise
