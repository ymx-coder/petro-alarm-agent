"""严格只读工具封装层：服务端参数校验、RBAC 权限守卫、字段精简投影与审计记录。"""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime
from typing import Any, Literal

from petro_alarm_agent.exceptions import AuthorizationError, DeviceNotFoundError, ValidationError
from petro_alarm_agent.logging_utils import audit_log
from petro_alarm_agent.schemas import (
    CompactAlarmItem,
    CompactDeviceStatus,
    DeviceCandidate,
    DeviceRecord,
    OperatorContext,
    SOPSearchHit,
)
from petro_alarm_agent.security import (
    check_bulk_export_or_unauthorized_scope,
    ensure_zone_access,
    extract_device_ids,
    extract_fault_codes,
    sanitize_text_input,
    validate_device_id,
    validate_fault_code,
    validate_hours_window,
    validate_operator_context,
)
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.storage.base import PetroRepository

logger = logging.getLogger("petro_alarm_agent.tools")


def _bounded_metrics(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    out: dict[str, Any] = {}
    for key, value in list(metrics.items())[:20]:
        if isinstance(value, (int, float, bool)) or value is None:
            out[str(key)[:64]] = value
        elif isinstance(value, str):
            out[str(key)[:64]] = value[:200]
        else:
            out[str(key)[:64]] = str(value)[:200]
    return out


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class ReadonlyToolService:
    """面向 FastAPI 与 LangGraph 的统一只读工具服务（不暴露任何写入/控制能力）。"""

    def __init__(
        self,
        repository: PetroRepository,
        audit_store: AuditStore | None = None,
        *,
        reference_time: datetime | None = None,
    ) -> None:
        self._repo = repository
        self._audit = audit_store
        self._reference_time = _ensure_utc(reference_time) if reference_time is not None else None

    @property
    def reference_time(self) -> datetime | None:
        """当前回放或实时参考时钟。"""
        return self._reference_time

    def assess_telemetry_freshness(
        self, last_reported_at: datetime
    ) -> tuple[int, Literal["fresh", "delayed", "stale", "clock_skew_future"]]:
        """评估高危区设备/机器人遥测回传新鲜度；回传时间超前参考时钟超过 60 秒标记为 clock_skew_future。"""
        now = _ensure_utc(self._reference_time) if self._reference_time is not None else datetime.now(UTC)
        reported = _ensure_utc(last_reported_at)
        raw = (now - reported).total_seconds()
        if raw < -60:
            return int(raw), "clock_skew_future"
        age_sec = max(0, int(raw))
        if raw <= 300:
            return age_sec, "fresh"
        if raw <= 1800:
            return age_sec, "delayed"
        return age_sec, "stale"

    def _audit_event(
        self,
        *,
        event_type: str,
        operator: OperatorContext,
        resource_id: str,
        session_id: str = "",
        request_id: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        audit_log(
            logger,
            event_type,
            operator=operator.operator_id,
            resource=resource_id,
            session=session_id,
            **(details or {}),
        )
        if self._audit is not None:
            try:
                self._audit.record(
                    event_type=event_type,
                    operator_id=operator.operator_id,
                    resource_id=resource_id,
                    session_id=session_id,
                    request_id=request_id,
                    details=details,
                )
            except Exception as exc:  # 只读查询不被审计故障拖垮
                logger.warning("审计写入失败（已隔离）: %s", exc)

    def authorized_device(self, operator: OperatorContext, device_id: str) -> DeviceRecord:
        """按标准位号取设备并核验分区。上层无需绕过服务层直接访问仓库。"""
        validate_operator_context(operator)
        normalized_id = validate_device_id(device_id)
        record = self._repo.get_device(normalized_id)
        if record is None:
            raise DeviceNotFoundError(f"未找到设备 {normalized_id}。")
        ensure_zone_access(operator, record.zone, record.device_id)
        return record

    def validate_chat_target(
        self,
        *,
        operator: OperatorContext,
        message: str,
        device_hint: str | None,
        fault_hint: str | None,
        session_id: str,
        request_id: str,
    ) -> tuple[str, str | None, str | None]:
        """预检可同时用于 HTTP 流建立前和直接调用图的场景。一次聚焦一个设备与故障。"""
        try:
            validate_operator_context(operator)
            clean = sanitize_text_input(message, field_name="message", max_length=2000, allow_multiline=True)
            check_bulk_export_or_unauthorized_scope(clean, operator)
            devices = set(extract_device_ids(clean))
            codes = set(extract_fault_codes(clean))
            if device_hint and device_hint.strip():
                devices.add(validate_device_id(device_hint))
            if fault_hint and fault_hint.strip():
                codes.add(validate_fault_code(fault_hint))
            for device_id in sorted(devices):
                self.authorized_device(operator, device_id)
            if len(devices) > 1 or len(codes) > 1:
                raise ValidationError(
                    "请每次只确认一台设备和一个故障码，核对请求提示与消息是否一致。"
                )
            return clean, next(iter(devices), None), next(iter(codes), None)
        except AuthorizationError as exc:
            self._audit_event(
                event_type="AUTH_DENIED",
                operator=operator,
                resource_id="chat_scope",
                session_id=session_id,
                request_id=request_id,
                details={"reason": exc.message},
            )
            raise

    def resolve_device(
        self,
        *,
        query: str,
        operator: OperatorContext,
        limit: int = 5,
        session_id: str = "",
        request_id: str = "",
    ) -> list[DeviceCandidate]:
        """利用别名与 pg_trgm 相似度在授权分区内筛选候选设备。"""
        try:
            validate_operator_context(operator)
            clean_q = sanitize_text_input(query, field_name="query", max_length=128)
        except AuthorizationError as exc:
            self._audit_event(
                event_type="AUTH_DENIED",
                operator=operator,
                resource_id=query[:64],
                session_id=session_id,
                request_id=request_id,
                details={"reason": exc.message, "tool": "resolve_device"},
            )
            raise

        candidates = self._repo.resolve_devices(
            clean_q,
            allowed_zones=operator.allowed_zones,
            limit=max(1, min(int(limit) if isinstance(limit,(int,float)) and math.isfinite(limit) else 5, 10)),
        )
        self._audit_event(
            event_type="TOOL_CALL",
            operator=operator,
            resource_id=clean_q,
            session_id=session_id,
            request_id=request_id,
            details={"tool": "resolve_device", "candidate_count": len(candidates)},
        )
        return candidates

    def get_device_status(
        self,
        *,
        device_id: str,
        operator: OperatorContext,
        compact: bool = True,
        session_id: str = "",
        request_id: str = "",
    ) -> dict[str, Any]:
        """服务端校验参数与分区权限后，查询设备最新上报状态（默认精简字段投影）。"""
        try:
            record = self.authorized_device(operator, device_id)
        except AuthorizationError as exc:
            self._audit_event(
                event_type="AUTH_DENIED",
                operator=operator,
                resource_id=device_id,
                session_id=session_id,
                request_id=request_id,
                details={"reason": exc.message, "tool": "get_device_status"},
            )
            raise

        if compact:
            recent = [
                a
                for a in self._repo.get_recent_alarms(
                    record.device_id, hours=24, reference_time=self._reference_time
                )
                if a.zone in operator.allowed_zones
            ]
            result = CompactDeviceStatus(
                device_id=record.device_id,
                name=record.name,
                zone=record.zone,
                status=record.status,
                key_metrics=_bounded_metrics(record.latest_metrics),
                last_reported_at=record.last_reported_at.isoformat(),
                alarm_count_24h=len(recent),
                critical_alarm_count_24h=sum(1 for a in recent if a.severity == "CRITICAL"),
                latest_fault_code=recent[0].fault_code if recent else None,
            ).model_dump()
        else:
            result = record.model_dump(mode="json")
        self._audit_event(
            event_type="TOOL_CALL",
            operator=operator,
            resource_id=record.device_id,
            session_id=session_id,
            request_id=request_id,
            details={"tool": "get_device_status", "zone": record.zone, "compact": compact},
        )
        return result

    def get_recent_alarms(
        self,
        *,
        device_id: str,
        operator: OperatorContext,
        hours: int = 24,
        compact: bool = True,
        limit: int | None = None,
        session_id: str = "",
        request_id: str = "",
    ) -> list[dict[str, Any]]:
        """服务端校验权限与时间窗口后，查询近 N 小时设备告警（可选条数上限）。"""
        try:
            valid_hours = validate_hours_window(hours)
            record = self.authorized_device(operator, device_id)
        except AuthorizationError as exc:
            self._audit_event(
                event_type="AUTH_DENIED",
                operator=operator,
                resource_id=device_id,
                session_id=session_id,
                request_id=request_id,
                details={"reason": exc.message, "tool": "get_recent_alarms"},
            )
            raise

        alarms = self._repo.get_recent_alarms(
            record.device_id,
            hours=valid_hours,
            reference_time=self._reference_time,
        )
        # 分区调整后设备历史告警可能属于旧分区，仍须按告警本身的授权范围过滤。
        alarms = [alarm for alarm in alarms if alarm.zone in operator.allowed_zones]
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit):
                raise ValidationError("limit 必须为有限数值。")
            alarms = alarms[: max(1, min(int(limit), 1000))]
        self._audit_event(
            event_type="TOOL_CALL",
            operator=operator,
            resource_id=record.device_id,
            session_id=session_id,
            request_id=request_id,
            details={"tool": "get_recent_alarms", "hours": valid_hours, "count": len(alarms)},
        )
        if compact:
            return [
                CompactAlarmItem(
                    alarm_id=a.alarm_id,
                    device_id=a.device_id,
                    fault_code=a.fault_code,
                    severity=a.severity,
                    title=a.title,
                    triggered_at=a.triggered_at.isoformat(),
                ).model_dump()
                for a in alarms
            ]
        return [a.model_dump(mode="json") for a in alarms]

    def search_sop(
        self,
        *,
        query: str,
        operator: OperatorContext,
        fault_code: str | None = None,
        device_type: str | None = None,
        top_k: int = 5,
        mode: str = "hybrid",
        session_id: str = "",
        request_id: str = "",
    ) -> list[SOPSearchHit]:
        """执行故障码精确匹配 + 向量语义混合召回，返回带出处的规程段落。"""
        try:
            validate_operator_context(operator)
            clean_q = sanitize_text_input(query, field_name="query", max_length=500)
        except AuthorizationError as exc:
            self._audit_event(
                event_type="AUTH_DENIED",
                operator=operator,
                resource_id="sop_search",
                session_id=session_id,
                request_id=request_id,
                details={"reason": exc.message, "tool": "search_sop"},
            )
            raise

        clean_fault = validate_fault_code(fault_code) if (fault_code and fault_code.strip()) else None
        clean_type = (
            sanitize_text_input(device_type, field_name="device_type", max_length=64).lower()
            if (device_type and device_type.strip())
            else None
        )
        if mode not in {"hybrid", "vector_only"}:
            raise ValidationError("未知规程检索模式。")
        hits = self._repo.search_sops(
            clean_q,
            fault_code=clean_fault,
            device_type=clean_type,
            top_k=max(1, min(int(top_k) if isinstance(top_k,(int,float)) and math.isfinite(top_k) else 5, 20)),
            mode=mode,
        )
        self._audit_event(
            event_type="TOOL_CALL",
            operator=operator,
            resource_id=clean_fault or "semantic",
            session_id=session_id,
            request_id=request_id,
            details={"tool": "search_sop", "mode": mode, "hits": len(hits)},
        )
        return hits
