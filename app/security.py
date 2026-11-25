"""JWT 签发与验签（单机演示形态的匿名身份）。

WHY 匿名 JWT 而非账号体系 / 飞书 OAuth：本项目的部署形态是单机演示，身份只需满足
「不可伪造」一条；引入账号表或 IdP 会把「能聊天」变成「先注册 / 先绑飞书」，
成本与收益完全倒挂。

安全边界：本模块只回答「你是谁」，不回答「你能做什么」——
第三方能力授权（lark_bindings）由 `shared/lark` 独立承担，两者互不依赖。
"""

from __future__ import annotations

import logging
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Final
from uuid import uuid4

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.errors import AUTH_IDENTITY_REQUIRED, AUTH_TOKEN_EXPIRED, AUTH_TOKEN_INVALID, APIError
from settings import get_settings

logger = logging.getLogger(__name__)

ALGORITHM: Final = "HS256"
# 令牌类型标记（不是凭据；S105 是「变量名含 token」的误报）。
TOKEN_TYPE_ACCESS: Final = "access"  # noqa: S105
ANON_SUB_PREFIX: Final = "anon_"

# 未配置密钥时的进程内兜底（dev/test）。进程级常量 → 同一进程内签发的 token 可互验。
_EPHEMERAL_SECRET: Final = secrets.token_urlsafe(48)
_ephemeral_warned = False

# auto_error=False：缺头时不抛 FastAPI 默认的 HTTPException，
# 由本模块统一抛 APIError → 走项目统一错误信封
_bearer = HTTPBearer(auto_error=False)

class CurrentUser(BaseModel):
    """已验签的调用方身份（路由层唯一可信的身份来源）。

    只放 `user_id`：JWT 不是用户档案，可变字段（昵称/配额/绑定状态）不进 token ——
    改了要等过期才生效，且会让「同一身份不同快照」这种问题无从排查。
    """

    user_id: str

def new_anonymous_user_id() -> str:
    """生成匿名主体 id（`anon_` + uuid4().hex）。

    WHY 用 hex 而非 `str(uuid4())`：`SessionManager._validate_label` 禁止 user_id 含 `.`，
    带连字符的 uuid 文本形式虽合规，但 hex 更短且天然无分隔符；前缀让日志/事件里
    一眼看出「这是演示期的匿名身份」，不必再去查是不是注册用户。
    """
    return f"{ANON_SUB_PREFIX}{uuid4().hex}"

def ensure_jwt_configured() -> None:
    """启动期校验：prod 缺 `JWT_SECRET` 直接失败，dev/test 只告警一次。

    WHY 分环境：单机演示要求 `git clone` 后能直接跑（不该强制先生成密钥），但空密钥
    等于没有签名 —— 生产环境必须 fail-closed，否则任何 token 都能被伪造。

    WHY 用模块级 `_ephemeral_warned` 而不是每次告警：`create_app` 在测试里会被反复调用，
    不去重会把日志刷满，反而淹没真正需要看的启动信息。
    """
    global _ephemeral_warned
    settings = get_settings()
    if settings.jwt_secret.get_secret_value().strip():
        return

    if settings.environment == "prod":
        raise RuntimeError(
            "JWT 密钥未配置，生产环境无法启动。请在 .env 或环境变量中设置 JWT_SECRET。"
        )

    if not _ephemeral_warned:
        _ephemeral_warned = True
        logger.warning("JWT_SECRET 未配置，使用进程内随机密钥")

def _secret() -> str:
    """取当前生效的签名密钥：配置优先，未配置则用进程内随机密钥（dev/test 兜底）。

    WHY 随机密钥是**进程级常量**而非每次调用新生成：同一进程内签发与验签必须用同一把
    钥匙，否则刚发出去的 token 立刻验不过（表现为「换到 token 就 401」）。
    """
    configured = get_settings().jwt_secret.get_secret_value().strip()
    return configured if configured else _EPHEMERAL_SECRET


def create_access_token(user_id: str, *, ttl_minutes: int | None = None) -> tuple[str, int]:
    """签发访问令牌，返回 `(token, expires_in_seconds)`。

    `ttl_minutes` 显式传参仅供测试构造过期 token（负数即已过期），业务路径一律走配置。
    载荷只含 `sub/typ/iat/exp`：`typ` 用于区分 access 与将来的 refresh，防止长 TTL 的
    refresh token 被直接当访问令牌使用。
    """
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
    """验签 + 校验必需声明；任何异常都转成 401 错误信封（不向上抛 PyJWT 原始异常）。

    两处必须显式声明，缺一即是漏洞：
    - `algorithms=[ALGORITHM]`：不传则接受 token 自报的 `alg`，攻击者可改成 `none`
      或换成非对称算法绕过验签（CVE 级经典坑）；
    - `options={"require": ["sub", "exp"]}`：没有 `exp` 的 token 等于永久凭据，
      签发端漏字段时必须在这里拦住，而不是默默接受。

    过期与非法分开报码：前端据此区分「自动换发」与「直接报错」。
    """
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

async def get_current_user(
    cred: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> CurrentUser:
    """FastAPI 依赖：从 `Authorization: Bearer <jwt>` 解析出可信身份。

    `_bearer` 用 `auto_error=False`：缺头时由本函数抛 `APIError`，走项目统一错误信封
    （前端只需解析一种错误格式），而不是 FastAPI 默认的 `{"detail": ...}`。

    校验 `typ == access`：为将来的 refresh token 预留护栏 —— 少了这一行，长 TTL 的
    refresh token 可以直接当访问令牌用，等于把「短 TTL」的设计意图整个作废。
    """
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