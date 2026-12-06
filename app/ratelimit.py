"""限流中间件：移动窗口（`limits`）+ 并发名额（长连接专用）。

WHY 纯 ASGI 而不是 BaseHTTPMiddleware / 装饰器：
- 并发名额的释放点只能是 `await self.app(...)` 返回的那一刻 —— 对 SSE 来说，
  那才是流真正结束（含客户端断开）。装饰器在 `return StreamingResponse(...)`
  时就返回了，body 一个字节都没发；
- 429 要写统一信封，这一层直接 `send` 最省事，不必经过 FastAPI 的响应构建；
- 与 `RequestContextMiddleware` 同构，中间件顺序可推理（见 app/main.py 注释）。

WHY `limits` 而不是自己写令牌桶：见 §5.1.3。必须用 `limits.aio.*` —— 同步策略
在事件循环里做 Redis IO 会阻塞整个进程。

WHY 并发名额仍然手写：`limits` 只有窗口策略，没有「进入-离开」配对的并发策略。
进程内计数在多 worker 下是「每进程 N 条」，且进程崩溃不会泄漏名额（dict 随进程消失）；
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

from limits import parse
from limits.aio.storage import Storage
from limits.aio.strategies import MovingWindowRateLimiter
from limits.storage import storage_from_string

from app.errors import RATE_LIMIT_UNAVAILABLE, RATE_LIMITED, error_body
from app.request_context import verified_user_id
from shared.logging import EVENT_LOGGER_NAME, log_event

logger = logging.getLogger(EVENT_LOGGER_NAME)

# 只有「新建一轮」的流式接口占并发名额。重连端点（`GET .../{turn_id}/stream`）不占：
# 它不产生 LLM 调用，只是挂回已有 turn；而断线瞬间旧连接可能尚未被内核回收，
# 占名额会把合法的重连打成 429（表现为「一断线就再也连不回来」）。
# 窗口限流仍照常生效 —— 重连风暴的防护靠它。
_STREAM_CREATE_PATHS: frozenset[str] = frozenset(
    {
        "/api/v1/interactions/text/stream",
        "/api/v1/interactions/voice/stream",
    }
)


@dataclass(frozen=True)
class RateLimitRule:
    """一条路径的限额：`per_minute` 恒生效；`concurrent` 非 None 时限并发。"""

    name: str
    per_minute: int
    concurrent: int | None = None


@dataclass(frozen=True)
class RateLimitConfig:

    enabled: bool = True
    per_minute: int = 60
    interactions_per_minute: int = 20
    stream_concurrent: int = 3

    storage_url: str = "async+memory://"
    fail_open: bool = True

    exempt_paths: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "/healthz",
                "/metrics",
                "/openapi.json",
                "/docs",
                "/redoc",
                "/.well-known/agent.json",
            }
        )
    )

    @classmethod
    def from_settings(cls, settings: Any) -> RateLimitConfig:
        return cls(
            enabled=settings.rate_limit_enabled,
            per_minute=settings.rate_limit_per_minute,
            interactions_per_minute=settings.rate_limit_interactions_per_minute,
            stream_concurrent=settings.rate_limit_stream_concurrent,
            storage_url=settings.rate_limit_storage_uri,
            fail_open=settings.rate_limit_fail_open,
        )

    def rule_for(self, path: str) -> RateLimitRule:
        """路径 → 规则。交互接口单独一档（它一次请求就是一次 LLM 调用）。"""
        if path.startswith("/api/v1/interactions/"):
            return RateLimitRule(
                name="interactions",
                per_minute=self.interactions_per_minute,
                # 并发名额只给「新建一轮」：重连是挂回已有 turn，不该被旧连接的名额卡住。
                concurrent=self.stream_concurrent if path in _STREAM_CREATE_PATHS else None,
            )
        return RateLimitRule(name="default", per_minute=self.per_minute)


class RateLimitMiddleware:
    """限流中间件：先过移动窗口，长连接再过并发名额。"""

    def __init__(self, app, config: RateLimitConfig) -> None:
        self.app = app
        self._cfg = config
        storage = storage_from_string(config.storage_url)
        if not isinstance(storage, Storage):
            raise TypeError(
                f"rate_limit_storage_uri 必须是异步后端（async+ 前缀）：{config.storage_url!r}"
            )

        self._limiter = MovingWindowRateLimiter(storage)
        self._items = {
            "default": parse(f"{config.per_minute}/minute"),
            "interactions": parse(f"{config.interactions_per_minute}/minute"),
        }
        self._active: dict[str, int] = {}

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or not self._cfg.enabled:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        # OPTIONS 是 CORS 预检：浏览器发的，不带 Authorization，按身份限流会误伤
        if scope.get("method") == "OPTIONS" or path in self._cfg.exempt_paths:
            await self.app(scope, receive, send)
            return

        identity = _identity(scope)
        rule = self._cfg.rule_for(path)

        try:
            allowed, retry_after = await self._take(identity, rule)
        except Exception as exc:
            # fail_open=False 且后端不可用：也必须走统一信封（503）。
            # WHY 不能让它往上冒：本层在 ExceptionMiddleware **外面**，裸异常只会
            # 落到 ServerErrorMiddleware，产出 `500 text/plain`，既没有信封，
            # 也没有 X-Request-Id（RequestContext 的 send 包装不会被触发）。
            await _reject_unavailable(send, path=path, identity=identity, error=exc)
            return
        if not allowed:
            await _reject(
                send,
                path=path,
                retry_after=retry_after,
                reason="rate",
                identity=identity,
            )
            return

        if rule.concurrent is None:
            await self.app(scope, receive, send)
            return

        if not self._enter(identity, rule.concurrent):
            await _reject(
                send, path=path, retry_after=1, reason="concurrent", identity=identity
            )
            return
        
        try:
            await self.app(scope, receive, send)
        finally:
            self._leave(identity)

    async def _take(self, identity: str, rule: RateLimitRule) -> tuple[bool, int]:
        """消费一次配额；返回 (是否放行, Retry-After)"""
        item = self._items[rule.name]
        key = f"{rule.name}:{identity}"
        try:
            if await self._limiter.hit(item, key):
                return True, 0
            stats = await self._limiter.get_window_stats(item, key)
        except Exception as exc:
            if not self._cfg.fail_open:
                raise
            log_event(
                logger,
                "ratelimit.degraded",
                level="ERROR",
                status="degraded",
                fields={"reason": "backend_error", "identity": identity, "error": str(exc)},
            )
            return True, 0
        return False, max(1, math.ceil(stats.reset_time - time.time()))

    def _enter(self, identity: str, limit: int) -> bool:
        current = self._active.get(identity, 0)
        if current >= limit:
            return False
        self._active[identity] = current + 1
        return True

    def _leave(self, identity: str) -> None:
        current = self._active.get(identity, 0)
        if current <= 1:
            self._active.pop(identity, None)
        else:
            self._active[identity] = current - 1

def _identity(scope: dict[str, Any]) -> str:
    """限流身份：用户 ID + 路径。"""
    headers = _header_map(scope)
    user_id = verified_user_id(headers.get("authorization"))
    if user_id:
        return f"user:{user_id}"
    client = scope.get("client") or ("unknown", 0)
    return f"ip:{client[0]}"

def _header_map(scope: dict[str,Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for k, v in scope.get("headers") or []:
        name = k.decode("latin-1").lower()
        if name not in headers:
            headers[name] = v.decode("latin-1")
    return headers

async def _reject(send: Any, *, path: str, retry_after: int, reason: str, identity: str) -> None:
    """429：超限或并发名额用尽。"""
    message = "并发连接过多，请稍后重试" if reason == "concurrent" else "请求过于频繁，请稍后重试"
    log_event(
        logger,
        "ratelimit.rejected",
        level="WARNING",
        status="rejected",
        code=RATE_LIMITED,
        fields={"path": path, "reason": reason, "identity": identity, "retry_after_s": retry_after},
    )
    await _send_json(
        send,
        status=429,
        code=RATE_LIMITED,
        message=message,
        path=path,
        headers=[(b"retry-after", str(retry_after).encode("latin-1"))],
    )


async def _reject_unavailable(send: Any, *, path: str, identity: str, error: Exception) -> None:
    """503：限流后端不可用且配置为 fail-closed。

    WHY 503 而不是 500：这不是本服务的逻辑错误，是依赖不可用；语义上 503 才允许
    客户端/网关重试。WHY 必须自己 send：见 __call__ 里的注释 —— 抛出去就只剩
    `500 text/plain`，信封与 trace_id 全丢。
    """
    log_event(
        logger,
        "ratelimit.unavailable",
        level="ERROR",
        status="degraded",
        code=RATE_LIMIT_UNAVAILABLE,
        fields={"path": path, "identity": identity, "error": str(error)},
    )
    await _send_json(
        send,
        status=503,
        code=RATE_LIMIT_UNAVAILABLE,
        message="限流服务暂时不可用，请稍后重试",
        path=path,
        headers=[(b"retry-after", b"5")],
    )


async def _send_json(
    send: Any,
    *,
    status: int,
    code: str,
    message: str,
    path: str,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    """写一个带统一信封的 JSON 响应（此层在 FastAPI 之下，拿不到 JSONResponse）。"""
    body = json.dumps(error_body(code, message, path), ensure_ascii=False).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"cache-control", b"no-store"),
                *(headers or []),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})