"""服务端 HMAC-SHA256 JWT 签发、验签与加盐 PBKDF2 操作员 RBAC 注册表。

设计原则：
- 彻底禁止客户端通过 X-Operator-Role / X-Allowed-Zones 明文头声明自身权限；
- 所有业务接口仅信任经服务端秘钥签名的 Bearer Token，并在验签后与服务端操作员目录交叉核验账号启用状态；
- 口令校验采用每操作员独立盐值的 PBKDF2-HMAC-SHA256（120,000 次迭代），不在源码中硬编码登录口令；
- 管理员账号绝不与普通操作员共用默认演示口令，支持按账号独立口令映射；
- 认证失败前统一执行恒定开销 PBKDF2 计算并返回统一失败提示，避免账号枚举与时序侧信道。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import re
import secrets
import time
from dataclasses import dataclass
from typing import Literal

from petro_alarm_agent.config import validate_passcode_config, validate_secret_key_strength
from petro_alarm_agent.exceptions import AuthenticationError
from petro_alarm_agent.schemas import OperatorContext

_PBKDF2_ITERATIONS = 120_000
_DUMMY_SALT = "petro-iam-v2:__timing_equalizer__"
_DUMMY_HASH = "0" * 64
_UNIFIED_AUTH_FAIL_MSG = "认证失败：操作员账号不可用或凭证无效。"
MAX_TOKEN_TTL_SECONDS = 86400
_CLOCK_LEEWAY_SECONDS = 60
_MAX_TOKEN_CHARS = 8192
_B64URL_SEGMENT = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class RegisteredOperator:
    """服务端 IAM 目录中的操作员记录。"""

    operator_id: str
    role: Literal["duty_operator", "zone_supervisor", "plant_admin"]
    allowed_zones: tuple[str, ...]
    active: bool = True
    passcode_hash: str = ""
    passcode_salt: str = ""


def _pbkdf2_hash(text: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        text.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    )
    return dk.hex()


def default_operator_registry(
    demo_passcode: str = "",
    *,
    admin_demo_passcode: str = "",
    operator_passcodes: dict[str, str] | None = None,
) -> dict[str, RegisteredOperator]:
    """默认演示用服务端操作员目录（生产环境应替换为企业 SSO / OIDC / 数据库 IAM）。"""
    specs: list[
        tuple[str, Literal["duty_operator", "zone_supervisor", "plant_admin"], tuple[str, ...], bool]
    ] = [
        ("op_zone_a", "duty_operator", ("ZONE_A",), True),
        ("op_zone_b", "duty_operator", ("ZONE_B",), True),
        ("op_zone_c", "duty_operator", ("ZONE_C",), True),
        ("op_zone_d", "duty_operator", ("ZONE_D",), True),
        ("sup_ab", "zone_supervisor", ("ZONE_A", "ZONE_B"), True),
        ("admin_chief", "plant_admin", ("ZONE_A", "ZONE_B", "ZONE_C", "ZONE_D"), True),
        ("op_disabled", "duty_operator", ("ZONE_A",), False),
    ]
    validate_passcode_config(demo_passcode, field_name="demo_passcode")
    validate_passcode_config(admin_demo_passcode, field_name="admin_demo_passcode")
    known_ids = {spec[0] for spec in specs}
    explicit_map: dict[str, str] = {}
    for raw_id, raw_passcode in (operator_passcodes or {}).items():
        if not isinstance(raw_id, str) or not isinstance(raw_passcode, str):
            raise ValueError("operator_passcodes 的账号与口令必须为字符串。")
        operator_id = raw_id.strip()
        if operator_id in explicit_map:
            raise ValueError(f"operator_passcodes 账号键 strip 后重复: {operator_id}")
        if operator_id not in known_ids:
            raise ValueError(f"operator_passcodes 包含未知操作员账号: {operator_id}")
        if not raw_passcode:
            raise ValueError(f"operator_passcodes[{operator_id}] 口令不能为空。")
        explicit_map[operator_id] = validate_passcode_config(
            raw_passcode, field_name=f"operator_passcodes[{operator_id}]"
        )
    # 管理员口令不得与任一非管理员口令相同，否则共享口令即可提权（极限#2）
    admin_assigned = explicit_map.get("admin_chief", admin_demo_passcode)
    non_admin_assigned = {
        explicit_map.get(op_id, demo_passcode)
        for op_id, role, _zones, _active in specs
        if role != "plant_admin"
    }
    if admin_assigned and admin_assigned in non_admin_assigned:
        raise ValueError("管理员口令不得与普通操作员口令相同。")
    entries: dict[str, RegisteredOperator] = {}
    for op_id, role, zones, active in specs:
        salt = f"petro-iam-v2:{op_id}"
        if op_id in explicit_map:
            assigned = explicit_map[op_id]
        elif role == "plant_admin":
            # 管理员禁止共用普通演示口令，必须单独配置 ADMIN_DEMO_PASSCODE 或 OPERATOR_PASSCODES_JSON
            assigned = admin_demo_passcode
        else:
            assigned = demo_passcode
        digest = _pbkdf2_hash(assigned, salt) if assigned else ""
        entries[op_id] = RegisteredOperator(
            operator_id=op_id,
            role=role,
            allowed_zones=zones,
            active=active,
            passcode_hash=digest,
            passcode_salt=salt,
        )
    return entries


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    """严格规范 base64url 解码：拒绝非法字符、多余填充与非规范尾比特（防令牌可塑）。"""
    if not encoded or not _B64URL_SEGMENT.match(encoded) or len(encoded) % 4 == 1:
        raise ValueError("非规范 base64url 段")
    padding = "=" * (-len(encoded) % 4)
    decoded = base64.b64decode(encoded + padding, altchars=b"-_", validate=True)
    if _b64url_encode(decoded) != encoded:
        raise ValueError("非规范 base64url 编码")
    return decoded


def _clamp_ttl(ttl_seconds: int) -> int:
    return max(1, min(int(ttl_seconds), MAX_TOKEN_TTL_SECONDS))


def _numeric_claim(payload: dict, name: str, *, required: bool) -> float | None:
    raw = payload.get(name)
    if raw is None:
        if required:
            raise AuthenticationError(f"认证令牌缺少合法 {name} 时间声明。")
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise AuthenticationError(f"认证令牌 {name} 时间声明非法。")
    try:
        value = float(raw)
    except (OverflowError, ValueError):
        raise AuthenticationError(f"认证令牌 {name} 时间声明非法。") from None
    if not math.isfinite(value):
        raise AuthenticationError(f"认证令牌 {name} 时间声明非法。")
    return value


class AuthService:
    """无外部密钥依赖的 HS256 JWT 签发与验签器。"""

    def __init__(
        self,
        *,
        secret_key: str,
        ttl_seconds: int = 3600,
        registry: dict[str, RegisteredOperator] | None = None,
        demo_passcode: str = "",
        admin_demo_passcode: str = "",
        operator_passcodes: dict[str, str] | None = None,
    ) -> None:
        validated = validate_secret_key_strength(secret_key)
        self._secret = validated.encode("utf-8")
        self._ttl = _clamp_ttl(ttl_seconds)
        self._registry = (
            registry
            if registry is not None
            else default_operator_registry(
                demo_passcode,
                admin_demo_passcode=admin_demo_passcode,
                operator_passcodes=operator_passcodes,
            )
        )

    def authenticate_and_issue_token(self, operator_id: str, passcode: str) -> str:
        """校验操作员加盐 PBKDF2 口令后签发带角色与分区声明的 HS256 JWT（恒定计算防枚举）。"""
        entry = self._registry.get(operator_id)
        if entry is None or not entry.active or not entry.passcode_hash:
            # 无论账号不存在、禁用还是未配置口令，统一执行一次 dummy PBKDF2 抹平时序差异
            dummy_candidate = _pbkdf2_hash(passcode, _DUMMY_SALT)
            hmac.compare_digest(_DUMMY_HASH, dummy_candidate)
            raise AuthenticationError(_UNIFIED_AUTH_FAIL_MSG)

        candidate = _pbkdf2_hash(passcode, entry.passcode_salt)
        if not hmac.compare_digest(entry.passcode_hash, candidate):
            raise AuthenticationError(_UNIFIED_AUTH_FAIL_MSG)
        return self.issue_token_for_operator(entry.operator_id)

    def issue_token_for_operator(self, operator_id: str, *, ttl_seconds: int | None = None) -> str:
        """按服务端目录中真实登记的权限为操作员签发令牌。"""
        entry = self._registry.get(operator_id)
        if entry is None or not entry.active:
            raise AuthenticationError(f"无法为无效或已禁用账号签发令牌: {operator_id}")
        now = int(time.time())
        effective_ttl = _clamp_ttl(ttl_seconds if ttl_seconds is not None else self._ttl)
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": entry.operator_id,
            "role": entry.role,
            "zones": list(entry.allowed_zones),
            "iat": now,
            "nbf": now,
            "exp": now + effective_ttl,
            "jti": secrets.token_hex(16),
        }
        h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"

    def verify_bearer_token(self, authorization_header: str | None) -> OperatorContext:
        """校验 Authorization: Bearer <token> 签名、有效期与服务端目录一致性。"""
        if not authorization_header or not isinstance(authorization_header, str):
            raise AuthenticationError("缺少 Authorization Bearer 认证令牌。")
        parts = authorization_header.strip().split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise AuthenticationError("Authorization 头格式错误，必须为 Bearer <token>。")

        token = parts[1]
        if len(token) > _MAX_TOKEN_CHARS:
            raise AuthenticationError("JWT 长度超过上限。")
        segments = token.split(".")
        if len(segments) != 3:
            raise AuthenticationError("JWT 结构不完整。")

        h_b64, p_b64, sig_b64 = segments
        try:
            signing_input = f"{h_b64}.{p_b64}".encode("ascii")
            expected_sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
            actual_sig = _b64url_decode(sig_b64)
        except (UnicodeEncodeError, ValueError, binascii.Error) as exc:
            raise AuthenticationError("JWT 解码失败。") from exc

        # 严格 Verify-Then-Parse：必须先完成恒定时间验签，再解码和 JSON 解析未信任载荷
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise AuthenticationError("JWT 签名无效，疑似伪造或已被篡改。")

        try:
            header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
            payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        except (
            UnicodeDecodeError,
            AttributeError,
            TypeError,
            ValueError,
            binascii.Error,
            json.JSONDecodeError,
            RecursionError,
        ) as exc:
            raise AuthenticationError("JWT 解码失败。") from exc

        if not isinstance(header, dict) or not isinstance(payload, dict):
            raise AuthenticationError("JWT 载荷结构非法。")
        if header.get("alg") != "HS256":
            raise AuthenticationError("不支持的 JWT 签名算法。")
        if header.get("typ") not in (None, "JWT"):
            raise AuthenticationError("不支持的 JWT 类型。")

        now = time.time()
        exp = _numeric_claim(payload, "exp", required=True)
        iat = _numeric_claim(payload, "iat", required=True)
        nbf = _numeric_claim(payload, "nbf", required=False)
        assert exp is not None and iat is not None
        if exp <= now:
            raise AuthenticationError("认证令牌已过期，请重新登录。")
        if iat > now + _CLOCK_LEEWAY_SECONDS:
            raise AuthenticationError("认证令牌签发时间在未来，拒绝访问。")
        if nbf is not None and nbf > now + _CLOCK_LEEWAY_SECONDS:
            raise AuthenticationError("认证令牌尚未生效。")
        if exp <= iat or exp - iat > MAX_TOKEN_TTL_SECONDS:
            raise AuthenticationError("认证令牌有效期不合法或超过最长寿命。")

        sub = payload.get("sub")
        if not isinstance(sub, str) or not sub:
            raise AuthenticationError("令牌主体标识非法。")
        entry = self._registry.get(sub)
        if entry is None or not entry.active:
            raise AuthenticationError("令牌对应账号不存在或已停用。")

        zones_raw = payload.get("zones")
        if not isinstance(zones_raw, list) or not all(isinstance(z, str) for z in zones_raw):
            raise AuthenticationError("令牌权限声明格式非法。")
        if payload.get("role") != entry.role or zones_raw != list(entry.allowed_zones):
            raise AuthenticationError("令牌权限声明与服务端目录不一致，拒绝访问。")

        try:
            return OperatorContext(
                operator_id=entry.operator_id,
                role=entry.role,
                allowed_zones=list(entry.allowed_zones),
            )
        except Exception as exc:  # 注入的 registry 条目非法也只应是认证失败
            raise AuthenticationError("令牌对应账号目录记录非法。") from exc
