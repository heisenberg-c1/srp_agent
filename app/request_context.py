"""请求级关联上下文（X-Request-Id 注入 / 透传 + 一轮交互的会话绑定）。

WHY 独立模块（而非塞进 `app/main.py`）：两件事同属「请求作用域」——
① ASGI 中间件：入口层一次绑定，使**全链路**（路由 / agent / MCP / 第三方库）的日志
都带同一个 `trace_id`；② `turn_context`：把 `session_id` / `user_id` 绑到一轮交互上，
使结构化事件能按会话/用户聚合。二者被「路由层」与「中间件」共用，放 app 层可避免
`shared/logging.py` 依赖 ASGI（底座必须能被纯 stdlib 环境 import）。

安全口径（06 章）：日志里的 `user_id` **只取自已验签的 `Authorization: Bearer <jwt>`**
（`_verified_user_id` 解签后取 `sub`），绝不采信 `X-User-Id` 这类客户端自报字段 ——
否则审计日志可被伪造，出事后按用户聚合会直接指向受害者。鉴权本身由
`app.security.get_current_user` + `SessionManager.resolve` 承担，本模块只负责「日志带对维度」。

`X-Request-Id` 仍是纯关联标识（不参与鉴权），仅做净化后用于日志串联与响应回写。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final
from uuid import uuid4

from app.security import decode_token
from shared.logging import (
    EVENT_LOGGER_NAME,
    bind_context,
    current_trace_id,
    current_user_id,
    log_event,
    log_request_finished,
    unbind_context,
)

logger = logging.getLogger(EVENT_LOGGER_NAME)

# 关联 id 的请求头（响应回写同名头：调用方可直接拿 trace_id 去 grep 全链路日志）。
REQUEST_ID_HEADER: Final = "x-request-id"
REQUEST_ID_HEADER_OUT: Final = "X-Request-Id"
# USER_ID_HEADER: Final = "x-user-id"

# trace_id 前缀：一眼区分「调用方传入」与「服务端生成」（排查时不必翻文档）。
TRACE_ID_PREFIX: Final = "req_"

# 事件字段名常量（禁止散落字面量；与 §C3 结构化事件字段同名同义）。
FIELD_METHOD: Final = "method"
FIELD_PATH: Final = "path"
FIELD_SOURCE: Final = "source"
FIELD_STATUS_CODE: Final = "status_code"
FIELD_SESSION_CREATED: Final = "session_created"

# 交互终态：与 `finished_reason` / SSE error 帧同源（业务失败与传输失败必须可区分）。
STATUS_COMPLETED: Final = "completed"
STATUS_ERROR: Final = "error"
# SSE error 帧对应的错误码（流内异常：图运行中断 / 会话错误 / ASR 边界错误）。
CODE_STREAM_ERROR: Final = "stream_error"

# HTTP 状态码阈值：< 400 视为成功（与 `request.finished` 的 status 口径一致）。
_HTTP_ERROR_THRESHOLD: Final = 400
# 未收到响应起始帧（客户端中途断开）时的兜底状态码：不得把「无响应」记成成功。
_STATUS_UNKNOWN: Final = 500

# ASGI scope 键：承载「本轮请求最终解析出的会话 id」（跨任务可见的可变容器）。
SESSION_HOLDER_KEY: Final = "srp_session_holder"

# 当前请求的会话容器（ContextVar 指向共享的可变对象；见 `bind_resolved_session` 的 WHY）。
_session_holder: ContextVar[_SessionHolder | None] = ContextVar("srp_session_holder", default=None)


@dataclass
class _SessionHolder:
    """可变容器：让「路由解析出的会话 id」回传到中间件的收尾事件。

    WHY 容器而非直接再绑一次 ContextVar：值通道（`shared.logging` 的 `_session_id`）
    的传播依赖「同 Task 同 Context」——`async def` 路由下确实能回传，但 `def` 路由走
    线程池（复制 Context）、或中间件链上出现任何 task 边界时会静默断掉（实测：
    `def` 路由里 set 的值，中间件读到的仍是自己入口 bind 的旧值）。

    容器是**共享对象引用**：即使 Context 被复制，复制出来的是同一个对象，路由往里写、
    中间件随后读，不受 Context 隔离影响。故收尾事件取 holder、不赌传播语义。
    """

    session_id: str | None = None
    resolved: bool = False


def new_trace_id() -> str:
    """生成服务端 trace_id（调用方未透传时使用）。"""
    return f"{TRACE_ID_PREFIX}{uuid4().hex[:16]}"


@contextmanager
def turn_context(*, session_id: str | None, user_id: str | None) -> Iterator[str]:
    """把一轮交互的会话/用户绑到日志上下文，`yield` 当前 trace_id。

    WHY contextmanager 而非裸 bind/unbind：调用点若中途抛异常（图运行失败、
    客户端断开），只有 `finally` 里的复位能保证**不串号** —— 上一个用户的
    `user_id` 顺着 ContextVar 继承进下一个请求的日志，比丢字段严重得多。

    trace_id 由中间件绑定；此处只补会话/用户维度，并原样返回 trace_id 供调用方
    记 `request.finished`（不必再读一次 ContextVar，语义更直白）。
    """
    trace_id = current_trace_id() or new_trace_id()
    tokens = bind_context(trace_id=trace_id, session_id=session_id, user_id=user_id)
    try:
        yield trace_id
    finally:
        unbind_context(tokens)


def finish_turn(
    *,
    status: str,
    duration_ms: int,
    code: str | None = None,
    **fields: Any,
) -> None:
    """记一轮交互的收尾事件（`request.finished`）—— 交互层与 HTTP 层共用同一口径。

    WHY 共用函数而非各自拼字段：`trace_id`/`duration_ms`/`status` 三个键必须同名同义，
    否则「同一轮交互在事件表里两条记录、字段对不上」，聚合统计直接失效。

    WHY 必须 `**fields` 展开而不是 `fields=fields`：`log_request_finished` 的签名是
    `**fields`，多包一层会让整批字段落进 `fields["fields"]` 子字典 —— 事件表里
    `session_id`/`source` 全变成 NULL（而 ContextVar 回退会「碰巧」补上 session_id，
    把问题藏成「只在 `def` 路由/跨 task 时才丢」的偶发故障）。
    """
    log_request_finished(
        logger,
        status=status,
        duration_ms=duration_ms,
        code=code,
        **fields,
    )


def elapsed_ms(started: float) -> int:
    """端到端耗时（毫秒，整型）：从 `time.perf_counter()` 基线起算。"""
    return int((time.perf_counter() - started) * 1000)


def bind_resolved_session(session_id: str, *, user_id: str | None = None) -> None:
    """把路由层解析出的会话 id 绑到日志上下文，并回传给中间件的收尾事件。

    调用点：`_resolve_session`（发号/归属校验之后）与 `POST /sessions`（新建会话之后）。
    调用之后本请求内（含 SSE 生成器）的日志都带 `session=`，中间件的 `request.finished`
    也能带上会话维度 —— 否则「按会话排查」在入口事件上直接断链。
    """
    holder = _session_holder.get()
    if holder is not None:
        holder.session_id = session_id
        holder.resolved = True
    if user_id is None:
        user_id = current_user_id()
    bind_context(trace_id=current_trace_id(), session_id=session_id, user_id=user_id)


class RequestContextMiddleware:
    """纯 ASGI 中间件：注入/透传 `X-Request-Id`，绑定日志上下文，回写响应头。

    WHY 纯 ASGI 而非 `BaseHTTPMiddleware`：后者把响应体包成流并额外起任务，
    对 SSE 实时性与「客户端断开时 finally 的执行时机」都有影响；本项目 SSE 是主链路，
    不引入多余的缓冲层。

    行为：
    - 请求头 `X-Request-Id` 有值 → 清洗后沿用（跨服务/前端串联）；否则服务端生成；
    - 绑定 `trace_id` + **已验签的** `user_id`（解 `Authorization` 头；解不出则留空，
      401 由路由依赖决定，本层不拦截）；会话维度分两级：`X-Session-Id` 只作
      `request.received` 的线索，`request.finished` 只认路由经 `bind_resolved_session`
      写入的权威值（未解析则为空，不采信客户端自报）；
    - 记 `request.received`（method/path/source，**不含请求体**）；
    - 响应回写 `X-Request-Id`；
    - 请求结束（含异常）后记 `request.finished`（状态码 + 端到端耗时 + 会话）并复位上下文。
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            # lifespan / websocket 直通：本中间件只管 HTTP 请求作用域。
            await self.app(scope, receive, send)
            return

        headers = _header_map(scope)
        trace_id = headers.get(REQUEST_ID_HEADER) or new_trace_id()
        # 会话容器：`X-Session-Id` 只是**客户端自报的线索**（用于让 `request.received`
        # 先带上会话维度，方便把入口事件和后续链路对上）；权威会话 id 由路由解析后经
        # `bind_resolved_session` 覆盖，并置 `resolved=True`。
        holder = _SessionHolder(session_id=headers.get("x-session-id"))
        scope[SESSION_HOLDER_KEY] = holder
        tokens = bind_context(
            trace_id=trace_id,
            # WHY 不预绑客户端头：`log_event` 在显式参数为 None 时会**回退读 ContextVar**，
            # 预绑会让自报值顺着回退漏进 `request.finished`（收尾事件只认权威值）。
            # 入口事件需要线索时由 `log_event(session_id=...)` 显式传入，不占这个通道。
            session_id=None,
            user_id=verified_user_id(headers.get("authorization")) or current_user_id(),
        )
        holder_token = _session_holder.set(holder)
        started = time.perf_counter()
        status_code = _STATUS_UNKNOWN
        try:
            log_event(
                logger,
                "request.received",
                status="received",
                # 仅作线索：客户端自报的会话 id 让入口事件也能先归到会话；
                # 它**不会**进入 `request.finished`（那里只认路由解析出的权威值）。
                session_id=holder.session_id,
                fields={
                    FIELD_METHOD: scope.get("method"),
                    FIELD_PATH: scope.get("path"),
                    FIELD_SOURCE: "http",
                },
            )
            status_code = await self._run(scope, receive, send, trace_id=trace_id)
        finally:
            elapsed = elapsed_ms(started)
            ok = status_code < _HTTP_ERROR_THRESHOLD
            finish_turn(
                status=STATUS_COMPLETED if ok else STATUS_ERROR,
                duration_ms=elapsed,
                code=None if ok else f"status_{status_code}",
                # 会话维度只认**路由解析出的权威值**（`resolved=True` 才会被写入）：
                # `X-Session-Id` 是客户端自报的，未解析就采信等于让收尾事件可被伪造，
                # 「按会话聚合」会掺进不存在的会话。
                session_id=holder.session_id if holder.resolved else None,
                **{
                    FIELD_STATUS_CODE: status_code,
                    FIELD_METHOD: scope.get("method"),
                    FIELD_PATH: scope.get("path"),
                },
            )
            unbind_context(tokens)
            _session_holder.reset(holder_token)

    async def _run(self, scope: dict[str, Any], receive: Any, send: Any, *, trace_id: str) -> int:
        """驱动下游 ASGI 调用，截下响应起始帧以回写 `X-Request-Id` 并记状态码。"""
        status_code = _STATUS_UNKNOWN

        async def _send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", _STATUS_UNKNOWN))
                raw = list(message.get("headers") or [])
                if not any(k.decode("latin-1").lower() == REQUEST_ID_HEADER for k, _ in raw):
                    raw.append(
                        (REQUEST_ID_HEADER_OUT.encode("latin-1"), trace_id.encode("latin-1"))
                    )
                message = {**message, "headers": raw}
            await send(message)

        await self.app(scope, receive, _send_wrapper)
        return status_code


def _header_map(scope: dict[str, Any]) -> dict[str, str]:
    """把 ASGI 的 `[(bytes, bytes)]` 头列表转成小写键 dict（重复键取首个）。"""
    headers: dict[str, str] = {}
    for key, value in scope.get("headers") or []:
        name = key.decode("latin-1").lower()
        if name not in headers:
            headers[name] = value.decode("latin-1")
    return headers


def verified_user_id(authorization: str | None) -> str | None:
    """从 `Authorization: Bearer <jwt>` 解出**已验签**的 `user_id`；解不出返回 None。

    WHY 在中间件里解一次而不是等路由回传：`request.received` 在路由之前就打，只有入口
    就能确定的信息才来得及；且 `/sessions`、`/logs/*`、`/auth/me` 等路由不走
    `turn_context`，靠路由回传会漏掉这些请求的 user 维度。

    WHY 不抛异常：本层只负责「日志带对维度」，真正的 401 由 `get_current_user` 决定 ——
    在这里抛错会让错误信封都发不出去。代价是每请求多一次 HMAC（微秒级，纯 CPU 无 IO）。

    WHY 用 `lower()` 比较 scheme：RFC 7235 规定认证方案大小写不敏感，而标准写法是
    `Bearer`（首字母大写）—— 少这一次归一化会让「鉴权能过、日志却缺 user」，最难排查。
    """
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    try:
        return str(decode_token(authorization.split(" ", 1)[1].strip())["sub"])
    except Exception:
        return None


__all__ = [
    "CODE_STREAM_ERROR",
    "FIELD_METHOD",
    "FIELD_PATH",
    "FIELD_SESSION_CREATED",
    "FIELD_SOURCE",
    "FIELD_STATUS_CODE",
    "REQUEST_ID_HEADER",
    "REQUEST_ID_HEADER_OUT",
    "SESSION_HOLDER_KEY",
    "STATUS_COMPLETED",
    "STATUS_ERROR",
    "TRACE_ID_PREFIX",
    "RequestContextMiddleware",
    "bind_resolved_session",
    "elapsed_ms",
    "finish_turn",
    "new_trace_id",
    "turn_context",
    "verified_user_id",
]
