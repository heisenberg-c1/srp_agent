"""JWT 签发与验签（单机演示形态的匿名身份）。

WHY 匿名 JWT 而非账号体系 / 飞书 OAuth：本项目的部署形态是单机演示，身份只需满足
「不可伪造」一条；引入账号表或 IdP 会把「能聊天」变成「先注册 / 先绑飞书」，
成本与收益完全倒挂。

安全边界：本模块只回答「你是谁」，不回答「你能做什么」——
第三方能力授权（lark_bindings）由 `shared/lark` 独立承担，两者互不依赖。
"""

from __future__ import annotations

# import logging
import secrets
from datetime import datetime, UTC, timedelta
from typing import Annotated, Any, Final
from uuid import uuid4

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.errors import AUTH_IDENTITY_REQUIRED, AUTH_TOKEN_EXPIRED, AUTH_TOKEN_INVALID, APIError
from settings import get_settings

# logger = logging.getLogger(__name__)

ALGORITHM: Final = "HS256"
TOKEN_TYPE_ACCESS: Final = "access"
ANON_SUB_PREFIX: Final = "anon_"

# 未配置密钥时的进程内兜底（dev/test）。进程级常量 → 同一进程内签发的 token 可互验。
_EPHEMERAL_SECRET: Final = secrets.token_urlsafe(48)
_ephemeral_warned = False

# auto_error=False：缺头时不抛 FastAPI 默认的 HTTPException，
# 由本模块统一抛 APIError → 走项目统一错误信封
_bearer = HTTPBearer(auto_error=False)

class CurrentUser(BaseModel):
    user_id: str

def new_anonymous_user_id() -> str:
    return f"{ANON_SUB_PREFIX}{uuid4().hex}"

def ensure_jwt_configured() -> None:
    global _ephemeral_warned
    settings = get_settings()
    if settings.jwt_secret.get_secret_value().strip():
        return

    if settings.environment == "prod":
        raise RuntimeError("JWT 密钥未配置，生产环境无法启动。请在 .env 或环境变量中设置 JWT_SECRET。")

    if not _ephemeral_warned:
        _ephemeral_warned = True
        # logger.warning()
        #TODO: 这里应该使用shared中的日志根

def _secret() -> str:
    configured = get_settings().jwt_secret.get_secret_value().strip()
    return configured if configured else _EPHEMERAL_SECRET


def create_access_token(user_id: str, *, ttl_minutes: int | None = None) -> tuple[str, int]:
    ttl = ttl_minutes if ttl_minutes is not None else get_settings().jwt_ttl_minutes
    now = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "typ": TOKEN_TYPE_ACCESS,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
    }
    token = jwt.encode(payload, _secret(), algorithm=ALGORITHM)
    return token, ttl * 60

def decode_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(
            token,
            _secret(),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp"]}
        )
    except jwt.ExpiredSignatureError:
        raise APIError(AUTH_TOKEN_EXPIRED, "token 已过期", status_code=401) from None
    except jwt.InvalidTokenError:
        raise APIError(AUTH_TOKEN_INVALID, "token 无效", status_code=401) from None

async def get_current_user(cred: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> CurrentUser:  
    if cred is None:
        raise APIError(AUTH_IDENTITY_REQUIRED, "缺少身份认证信息", status_code=401)

    payload = decode_token(cred.credentials)
    if payload.get("typ") != TOKEN_TYPE_ACCESS:
        raise APIError(AUTH_TOKEN_INVALID, "token 类型不合法", status_code=401)
    return CurrentUser(user_id=payload["sub"])
    
CurrentUserDep = Annotated[CurrentUser, Depends(get_current_user)]

__all__ = [
    "ALGORITHM",
    "CurrentUser",
    "CurrentUserDep",
    "create_access_token",
    "decode_token",
    "ensure_jwt_configured",
    "get_current_user",
    "new_anonymous_user_id",
]