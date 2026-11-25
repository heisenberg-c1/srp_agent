"""认证路由：匿名令牌签发 + 身份自检。

WHY 只有"匿名"一种入口：单机演示形态下没有账号体系，前端首启自动换一个服务端签名的
身份，即可关闭「客户端自报 `X-User-Id`」造成的 IDOR 漏洞（06 章 §二）。将来接入账号
体系时，本文件新增 `POST /auth/login` 复用同一个 `create_access_token` —— 签发逻辑与
「怎么证明身份」解耦，改动面收敛在这里，验签与所有路由都不用动。

两个接口的定位：
- `POST /auth/anonymous`：**签发**（无凭据、无请求体；身份由服务端发号）；
- `GET  /auth/me`：**自检**（不是安全机制，是给前端省一次 401 抖动的探针）。
"""

from __future__ import annotations

import logging

from fastapi import APIRouter
from pydantic import BaseModel

from app.security import CurrentUserDep, create_access_token, new_anonymous_user_id

router = APIRouter(prefix="/auth", tags=["auth"])
logger = logging.getLogger(__name__)


class AnonymousTokenResponse(BaseModel):
    """签发结果：token 本体 + 有效期 + 服务端发号的身份。

    `user_id` 必须回给前端：token 换发后 `sub` 会变，前端要据此校正本地缓存并在身份
    变化时清掉旧 `sessionId`（旧会话不属于新身份，继续用只会 404）。
    """

    ok: bool = True
    access_token: str
    # 认证方案名（不是凭据；S105 是「字段名含 token」的误报）。
    token_type: str = "bearer"  # noqa: S105
    expires_in: int
    user_id: str


class MeResponse(BaseModel):
    """自检结果：只回身份，不回任何凭据（token 由调用方自己持有，服务端无需回显）。"""

    ok: bool = True
    user_id: str


@router.post("/anonymous", response_model=AnonymousTokenResponse, status_code=201)
async def issue_anonymous_token() -> AnonymousTokenResponse:
    """签发匿名访问令牌（无请求体、无凭据）。

    WHY 不让客户端传 `device_id` 当身份依据：device_id 由客户端提供、服务端无法验证
    归属 —— 攻击者填别人的 device_id 就能拿到别人的身份，等于把 IDOR 换个地方重开。
    匿名身份的正确形态是「服务端发号」，客户端只能持有、不能指定。

    WHY 返回 `user_id`：见 `AnonymousTokenResponse` —— 前端据此校正本地身份缓存。
    """
    user_id = new_anonymous_user_id()
    token, expires_in = create_access_token(user_id)
    logger.info("签发匿名令牌 user_id=%s", user_id)
    return AnonymousTokenResponse(
        access_token=token,
        expires_in=expires_in,
        user_id=user_id,
    )


@router.get("/me", response_model=MeResponse)
async def read_me(user: CurrentUserDep) -> MeResponse:
    """身份自检：回显验签后的 `user_id`。

    验证本身由 `CurrentUserDep` 在进入函数前完成（失败直接 401），函数体不需要任何
    校验代码 —— 这就是把「验签」做成依赖注入的价值。

    前端用途：① 启动时判断本地 token 是否仍被服务端认可（密钥轮换/重启/清库后会失效），
    失效则静默换发，避免用户第一条消息先失败一次；② 校正本地缓存的 `user_id`；
    ③ 将来扩展成「会话引导」接口（一次拿全绑定状态/配额），避免前端串行调多个接口。
    """
    return MeResponse(user_id=user.user_id)
