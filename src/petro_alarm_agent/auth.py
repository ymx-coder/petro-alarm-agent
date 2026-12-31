"""服务端 HMAC-SHA256 JWT 签发、验签与加盐 PBKDF2 操作员 RBAC 注册表。

设计原则：
- 彻底禁止客户端通过 X-Operator-Role / X-Allowed-Zones 明文头声明自身权限；
- 所有业务接口仅信任经服务端秘钥签名的 Bearer Token，并在验签后与服务端操作员目录交叉核验账号启用状态；
- 口令校验采用每操作员独立盐值的 PBKDF2-HMAC-SHA256（120,000 次迭代），不在源码中硬编码登录口令。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Literal

from petro_alarm_agent.exceptions import AuthenticationError
from petro_alarm_agent.schemas import OperatorContext

_PBKDF2_ITERATIONS = 120_000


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


def default_operator_registry(demo_passcode: str = "") -> dict[str, RegisteredOperator]:
    """默认演示用服务端操作员目录（生产环境应替换为企业 SSO / OIDC / 数据库 IAM）。"""
    specs: list[tuple[str, Literal["duty_operator", "zone_supervisor", "plant_admin"], tuple[str, ...], bool]] = [
        ("op_zone_a", "duty_operator", ("ZONE_A",), True),
        ("op_zone_b", "duty_operator", ("ZONE_B",), True),
        ("op_zone_c", "duty_operator", ("ZONE_C",), True),
        ("op_zone_d", "duty_operator", ("ZONE_D",), True),
        ("sup_ab", "zone_supervisor", ("ZONE_A", "ZONE_B"), True),
        ("admin_chief", "plant_admin", ("ZONE_A", "ZONE_B", "ZONE_C", "ZONE_D"), True),
        ("op_disabled", "duty_operator", ("ZONE_A",), False),
    ]
    entries: dict[str, RegisteredOperator] = {}
    for op_id, role, zones, active in specs:
        salt = f"petro-iam-v2:{op_id}"
        digest = _pbkdf2_hash(demo_passcode, salt) if demo_passcode else ""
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
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


class AuthService:
    """无外部密钥依赖的 HS256 JWT 签发与验签器。"""

    def __init__(
        self,
        *,
        secret_key: str,
        ttl_seconds: int = 3600,
        registry: dict[str, RegisteredOperator] | None = None,
        demo_passcode: str = "",
    ) -> None:
        if not secret_key or len(secret_key) < 32:
            raise ValueError("AUTH_SECRET_KEY 长度必须不少于 32 个字符。")
        self._secret = secret_key.encode("utf-8")
        self._ttl = ttl_seconds
        self._registry = (
            registry if registry is not None else default_operator_registry(demo_passcode)
        )

    def authenticate_and_issue_token(self, operator_id: str, passcode: str) -> str:
        """校验操作员加盐 PBKDF2 口令后签发带角色与分区声明的 HS256 JWT。"""
        entry = self._registry.get(operator_id)
        if entry is None or not entry.active:
            raise AuthenticationError("操作员不存在或已被禁用。")
        if not entry.passcode_hash:
            raise AuthenticationError(
                "当前环境未启用本地口令换证（请配置 DEMO_OPERATOR_PASSCODE 或接入企业 SSO）。"
            )
        candidate = _pbkdf2_hash(passcode, entry.passcode_salt)
        if not hmac.compare_digest(entry.passcode_hash, candidate):
            raise AuthenticationError("操作员凭证校验失败。")
        return self.issue_token_for_operator(entry.operator_id)

    def issue_token_for_operator(self, operator_id: str, *, ttl_seconds: int | None = None) -> str:
        """按服务端目录中真实登记的权限为操作员签发令牌。"""
        entry = self._registry.get(operator_id)
        if entry is None or not entry.active:
            raise AuthenticationError(f"无法为无效或已禁用账号签发令牌: {operator_id}")
        now = int(time.time())
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": entry.operator_id,
            "role": entry.role,
            "zones": list(entry.allowed_zones),
            "iat": now,
            "exp": now + (ttl_seconds if ttl_seconds is not None else self._ttl),
        }
        h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"

    def verify_bearer_token(self, authorization_header: str | None) -> OperatorContext:
        """校验 Authorization: Bearer <token> 签名、有效期与服务端目录一致性。"""
        if not authorization_header:
            raise AuthenticationError("缺少 Authorization Bearer 认证令牌。")
        parts = authorization_header.strip().split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise AuthenticationError("Authorization 头格式错误，必须为 Bearer <token>。")

        token = parts[1]
        segments = token.split(".")
        if len(segments) != 3:
            raise AuthenticationError("JWT 结构不完整。")

        h_b64, p_b64, sig_b64 = segments
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        try:
            actual_sig = _b64url_decode(sig_b64)
            header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
            payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        except Exception as exc:
            raise AuthenticationError("JWT 解码失败。") from exc

        if header.get("alg") != "HS256":
            raise AuthenticationError("不支持的 JWT 签名算法。")
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise AuthenticationError("JWT 签名无效，疑似伪造或已被篡改。")

        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            raise AuthenticationError("认证令牌已过期，请重新登录。")

        sub = str(payload.get("sub", ""))
        entry = self._registry.get(sub)
        if entry is None or not entry.active:
            raise AuthenticationError("令牌对应账号不存在或已停用。")

        if payload.get("role") != entry.role or list(payload.get("zones", [])) != list(
            entry.allowed_zones
        ):
            raise AuthenticationError("令牌权限声明与服务端目录不一致，拒绝访问。")

        return OperatorContext(
            operator_id=entry.operator_id,
            role=entry.role,
            allowed_zones=list(entry.allowed_zones),
        )
