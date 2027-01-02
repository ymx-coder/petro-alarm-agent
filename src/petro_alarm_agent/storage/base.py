"""存储与检索抽象基类 + PostgreSQL `pg_trgm` 近似三元组相似度算法。"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import datetime

from petro_alarm_agent.exceptions import ValidationError
from petro_alarm_agent.schemas import (
    AlarmRecord,
    DeviceCandidate,
    DeviceRecord,
    SOPDocument,
    SOPSearchHit,
)

_TOKEN_SPLIT = re.compile(r"[^\w\u4e00-\u9fff]+")


def extract_pg_trigrams(text: str) -> set[str]:
    """复现 PostgreSQL `pg_trgm` 的核心三元组切分（对中英文与设备号均保持稳定）。"""
    normalized = text.strip().lower()
    if not normalized:
        return set()
    trigrams: set[str] = set()
    for token in _TOKEN_SPLIT.split(normalized):
        if not token:
            continue
        padded = f"  {token} "
        for i in range(len(padded) - 2):
            trigrams.add(padded[i : i + 3])
    return trigrams


def pg_trgm_similarity(a: str, b: str) -> float:
    """计算与 PostgreSQL `similarity(a, b)` 相近的 Jaccard 三元组相似度。"""
    ta = extract_pg_trigrams(a)
    tb = extract_pg_trigrams(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union > 0 else 0.0


class PetroRepository(ABC):
    """设备台账、告警记录与检修规程检索仓库接口。"""

    backend_name: str = "unknown"

    def close(self) -> None:
        """Release repository-owned resources (no-op for short-lived handles)."""
        return None

    def is_empty(self) -> bool:
        """只有能确认全部业务表为空时，才允许开发环境自动加载样例。"""
        return False

    @abstractmethod
    def seed_data(
        self,
        *,
        devices: list[DeviceRecord],
        alarms: list[AlarmRecord],
        sops: list[SOPDocument],
    ) -> None:
        """幂等写入合成数据集。"""

    @abstractmethod
    def resolve_devices(
        self,
        query: str,
        *,
        allowed_zones: list[str],
        limit: int = 5,
    ) -> list[DeviceCandidate]:
        """利用别名与 pg_trgm 相似度在授权分区内筛选候选设备。"""

    @abstractmethod
    def get_device(self, device_id: str) -> DeviceRecord | None:
        """按标准设备号读取完整设备台账（权限由工具层校验）。"""

    @abstractmethod
    def get_recent_alarms(
        self,
        device_id: str,
        *,
        hours: int = 24,
        reference_time: datetime | None = None,
    ) -> list[AlarmRecord]:
        """查询设备在近 N 小时内的告警列表（按时间倒序）。"""

    @abstractmethod
    def search_sops(
        self,
        query: str,
        *,
        fault_code: str | None = None,
        device_type: str | None = None,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> list[SOPSearchHit]:
        """执行纯向量检索（vector_only）或故障码精确匹配+向量混合检索（hybrid）。"""


def _validate_int_bound(name: str, value: int, low: int, high: int) -> int:
    """两后端共用同一参数边界（70）：拒绝 bool/非整数与越界值，不再一端钳位一端报错。"""
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValidationError(
            f"参数 {name}={value!r} 超出允许范围 [{low}, {high}]。",
            details={name: value},
        )
    return value


def validate_resolve_limit(limit: int) -> int:
    return _validate_int_bound("limit", limit, 1, 10)


def validate_hours(hours: int) -> int:
    return _validate_int_bound("hours", hours, 1, 168)


def validate_top_k(top_k: int) -> int:
    return _validate_int_bound("top_k", top_k, 1, 20)


def validate_search_mode(mode: str) -> str:
    if mode not in ("hybrid", "vector_only"):
        raise ValidationError(f"未知规程检索模式: {mode!r}。", details={"mode": mode})
    return mode
