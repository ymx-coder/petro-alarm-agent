"""核心领域与 API 数据模型（Pydantic v2）。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator


def _ensure_aware_utc(value: datetime) -> datetime:
    """将无时区 naive 或非 UTC 时区 datetime 统一规范化为 UTC aware datetime。"""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class OperatorContext(BaseModel):
    """值班员身份与分区授权上下文。"""

    operator_id: str = Field(..., min_length=2, max_length=64)
    role: Literal["duty_operator", "zone_supervisor", "plant_admin"] = "duty_operator"
    allowed_zones: list[str] = Field(default_factory=lambda: ["ZONE_A"])


class DeviceRecord(BaseModel):
    """完整台账记录（数据库层）。"""

    device_id: str
    name: str
    short_name: str
    device_type: str
    zone: str
    location: str
    explosion_proof_grade: str
    status: Literal["NORMAL", "WARNING", "ALARM", "OFFLINE"]
    latest_metrics: dict[str, Any]
    full_ledger_metadata: dict[str, Any] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)
    last_reported_at: datetime

    @field_validator("device_id", "zone")
    @classmethod
    def _normalize_upper_fields(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("device_type")
    @classmethod
    def _normalize_device_type(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("last_reported_at")
    @classmethod
    def _normalize_last_reported_at(cls, value: datetime) -> datetime:
        return _ensure_aware_utc(value)


class DeviceCandidate(BaseModel):
    """设备消歧候选项（精简给模型与值班员核对）。"""

    device_id: str
    name: str
    short_name: str
    zone: str
    location: str
    status: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    matched_by: str


class CompactDeviceStatus(BaseModel):
    """精简后的设备最新上报状态与近24小时告警聚合摘要（避免重复灌入整份台账）。"""

    device_id: str
    name: str
    zone: str
    status: str
    key_metrics: dict[str, Any]
    last_reported_at: str
    alarm_count_24h: int = 0
    critical_alarm_count_24h: int = 0
    latest_fault_code: str | None = None


class AlarmRecord(BaseModel):
    """告警完整记录。"""

    alarm_id: str
    device_id: str
    zone: str
    fault_code: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    title: str
    description: str
    sensor_payload: dict[str, Any] = Field(default_factory=dict)
    triggered_at: datetime

    @field_validator("device_id", "zone", "fault_code")
    @classmethod
    def _normalize_upper_fields(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("triggered_at")
    @classmethod
    def _normalize_triggered_at(cls, value: datetime) -> datetime:
        return _ensure_aware_utc(value)


class CompactAlarmItem(BaseModel):
    """精简后的告警条目。"""

    alarm_id: str
    device_id: str
    fault_code: str
    severity: str
    title: str
    triggered_at: str


class SOPDocument(BaseModel):
    """石化巡检与检修规程文档。"""

    doc_id: str
    title: str
    section: str
    device_type: str
    fault_codes: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    content: str
    citation: str

    @field_validator("device_type")
    @classmethod
    def _normalize_device_type(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("fault_codes")
    @classmethod
    def _normalize_fault_codes(cls, values: list[str]) -> list[str]:
        return [str(v).strip().upper() for v in values if str(v).strip()]


class SOPSearchHit(BaseModel):
    """规程检索命中条目（带出处与召回来源）。"""

    doc_id: str
    title: str
    section: str
    fault_codes: list[str]
    excerpt: str
    citation: str
    score: float
    exact_code_match: bool = False
    vector_score: float = 0.0


class SOPSearchRequest(BaseModel):
    """规程检索请求。"""

    query: str = Field(..., min_length=1, max_length=500)
    fault_code: str | None = Field(default=None, max_length=64)
    device_type: str | None = Field(default=None, max_length=64)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector_only"] = "hybrid"

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: object) -> object:
        # 先 strip 再验 min_length：纯空白 query 必须 422，不能带着空白进检索
        return value.strip() if isinstance(value, str) else value

    @field_validator("fault_code")
    @classmethod
    def _normalize_optional_fault_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None

    @field_validator("device_type")
    @classmethod
    def _normalize_optional_device_type(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class ChatRequest(BaseModel):
    """多轮告警排查对话请求。"""

    session_id: str = Field(..., min_length=2, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)
    device_id_hint: str | None = Field(default=None, max_length=64)
    fault_code_hint: str | None = Field(default=None, max_length=64)

    @field_validator("session_id", "message", mode="before")
    @classmethod
    def _strip_required_text(cls, value: object) -> object:
        # 先 strip 再验长度：纯空白 session/message 必须报错，首尾空白不进会话键
        return value.strip() if isinstance(value, str) else value

    @field_validator("device_id_hint", "fault_code_hint", mode="before")
    @classmethod
    def _normalize_optional_hints(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        cleaned = value.strip().upper()
        return cleaned or None


FaultCodeSource = Literal["explicit", "single", "priority", "ambiguous"]


class ChatTurnResponse(BaseModel):
    """单轮排查响应。"""

    session_id: str
    answer: str
    active_device_id: str | None = None
    active_fault_code: str | None = None
    fault_code_source: FaultCodeSource | None = None

    @computed_field
    @property
    def confirmed_fault_code(self) -> str | None:
        """只返回用户指定的码。单一候选或严重度推荐不代表人工确认。"""
        return self.active_fault_code if self.fault_code_source == "explicit" else None

    selected_tool: str | None = None
    candidate_devices: list[DeviceCandidate] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    interrupted: bool = False
    interrupt_reason: str | None = None
    manual_action_guidance: str | None = None
    input_tokens_estimate: int = 0
    model_mode: str = "mock"
