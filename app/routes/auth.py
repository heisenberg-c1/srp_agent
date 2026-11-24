"""认证路由：匿名令牌签发 + 身份自检。

WHY 只有"匿名"一种入口：单机演示形态下没有账号体系，前端首启自动换一个
服务端签名的身份即可关闭 `X-User-Id` 伪造漏洞
将来接入账号体系时，本文件新增 `POST /auth/login` 复用同一个
`create_access_token`——签发逻辑与"怎么证明身份"解耦，改动面收敛在这里。
"""

from __future__ import annotations
import logging

from fastapi import APIRouter
from pydantic import BaseModel

from app.security import CurrentUserDep, create_access_token, new_anonymous_user_id

router = APIRouter(prefix="/auth", tags=["auth"])
logger = logging.getLogger(__name__)

class AnonymousTokenResponse(BaseModel):
    ok: bool = True
    access_token: str
    token_type: str =  "bearer"
    expires_in: int
    user_id: str

@router.post("/anonymous", response_model=AnonymousTokenResponse, status_code=201)
async def issue_anonymous_token():
    """签发匿名访问令牌（无请求体、无凭据）"""
    user_id = new_anonymous_user_id()
    token, expires_in = create_access_token(user_id)
    logger.info("签发匿名令牌 user_id=%s", user_id)
    return AnonymousTokenResponse(
        access_token=token,
        expires_in=expires_in,
        user_id=user_id,
    )

@router.get("/me")
async def read_me(user: CurrentUserDep) -> dict[str, object]:
    """自检接口：前端启动时用它判断本地 token 是否仍然有效。"""
    return {"ok": True, "user_id": user.user_id}