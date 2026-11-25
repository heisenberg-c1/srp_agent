"""会话路由：发号 / 列表 / 删除（仅元数据），消息本体由 checkpointer 承载。

归属强校验经 `SessionManager.resolve/delete`（跨用户统一 404 `session_error.not_found`，
防枚举）。身份一律取自 `CurrentUserDep`（`Authorization: Bearer <jwt>` 的 `sub`），
客户端自报的 `X-User-Id` 不参与任何归属判定（06 章 §二）。

发号后调用 `bind_resolved_session`：新建会话的请求自身也应能按会话检索日志/事件。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response

from agent.runtime import AgentRuntime
from app.deps import get_runtime
from app.models import SessionCreated, SessionListResponse
from app.request_context import bind_resolved_session
from app.security import CurrentUserDep

router = APIRouter(tags=["sessions"])

RuntimeDep = Annotated[AgentRuntime, Depends(get_runtime)]


@router.post("/sessions", status_code=201, response_model=SessionCreated)
async def create_session(
    runtime: RuntimeDep,
    user: CurrentUserDep,
) -> SessionCreated:
    """创建会话：服务端 uuid4 发号（`thread_id == session_id` 契约，api.md §3.1）。

    归属 `user_id` **只能**来自 token 的 `sub`：会话的归属字段是唯一隔离边界，一旦允许
    从 body/query/header 指定，攻击者就能在 victim 名下建会话 —— 后续的归属校验、
    记忆写入都会以这个被污染的主键为准（06 章 §二）。
    """
    user_id = user.user_id
    ctx = await runtime.sessions.create(user_id=user_id)
    bind_resolved_session(ctx.session_id, user_id=user_id)
    return SessionCreated.from_context(ctx)


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(
    runtime: RuntimeDep,
    user: CurrentUserDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> SessionListResponse:
    """会话列表（按 created_at 降序）。"""
    user_id = user.user_id
    sessions = await runtime.sessions.list(user_id=user_id, limit=limit)
    return SessionListResponse(sessions=sessions)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id: str,
    runtime: RuntimeDep,
    user: CurrentUserDep,
) -> Response:
    """删除会话（仅元数据；checkpointer 线程清理为扩展项）。"""
    user_id = user.user_id
    await runtime.sessions.delete(user_id=user_id, session_id=session_id)
    return Response(status_code=204)
