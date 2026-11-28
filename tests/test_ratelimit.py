"""限流中间件：429 信封 / Retry-After / 豁免路径 / 并发名额 / 后端降级。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.ratelimit import RateLimitConfig, RateLimitMiddleware


async def _ok_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok", "more_body": False})


def _scope(path: str, *, ip: str = "1.2.3.4") -> dict[str, Any]:
    return {"type": "http", "path": path, "method": "POST", "headers": [], "client": (ip, 1234)}


def _sent() -> tuple[list[dict[str, Any]], Any]:
    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    return messages, send


async def test_over_limit_returns_429_with_retry_after() -> None:
    # 每个用例 new 一个中间件 = 一份独立的内存存储（storage_from_string 不缓存实例）。
    app = RateLimitMiddleware(_ok_app, RateLimitConfig(per_minute=1))
    messages, send = _sent()

    await app(_scope("/api/v1/sessions"), None, send)
    await app(_scope("/api/v1/sessions"), None, send)

    starts = [m for m in messages if m["type"] == "http.response.start"]
    assert [s["status"] for s in starts] == [200, 429]
    assert dict(starts[1]["headers"])[b"retry-after"].isdigit()
    assert b"rate.limited" in messages[-1]["body"]


async def test_health_is_exempt() -> None:
    app = RateLimitMiddleware(_ok_app, RateLimitConfig(per_minute=1))
    for _ in range(5):
        messages, send = _sent()
        await app(_scope("/healthz"), None, send)
        assert messages[0]["status"] == 200


async def test_stream_concurrency_limit() -> None:
    """并发名额：3 条流占满后，第 4 条立刻 429（不等流结束）。"""
    gate = asyncio.Event()

    async def slow_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        await gate.wait()          # 模拟一条还没推完的 SSE 流
        await _ok_app(scope, receive, send)

    app = RateLimitMiddleware(
        slow_app, RateLimitConfig(interactions_per_minute=100, stream_concurrent=3)
    )
    path = "/api/v1/interactions/text/stream"

    tasks = [asyncio.create_task(app(_scope(path), None, _sent()[1])) for _ in range(3)]
    await asyncio.sleep(0.05)      # 让 3 个任务都走到 gate.wait()，占满名额

    messages, send = _sent()
    await app(_scope(path), None, send)
    assert messages[0]["status"] == 429

    gate.set()
    await asyncio.gather(*tasks)


async def test_backend_failure_is_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Redis 挂了不该让全站 500：默认放行并留 degraded 事件。"""
    app = RateLimitMiddleware(_ok_app, RateLimitConfig(per_minute=1))

    async def boom(*args: Any, **kwargs: Any) -> bool:
        raise ConnectionError("redis down")

    monkeypatch.setattr(app._limiter, "hit", boom)
    messages, send = _sent()
    await app(_scope("/api/v1/sessions"), None, send)
    assert messages[0]["status"] == 200


async def test_backend_failure_is_503_envelope_when_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fail_open=False：后端不可用 → 503 信封（不是裸 500 text/plain）。"""
    app = RateLimitMiddleware(_ok_app, RateLimitConfig(per_minute=1, fail_open=False))

    async def boom(*args: Any, **kwargs: Any) -> bool:
        raise ConnectionError("redis down")

    monkeypatch.setattr(app._limiter, "hit", boom)
    messages, send = _sent()
    await app(_scope("/api/v1/sessions"), None, send)

    start = messages[0]
    assert start["status"] == 503
    assert dict(start["headers"])[b"retry-after"] == b"5"
    assert b"rate.unavailable" in messages[-1]["body"]


async def test_disabled_lets_everything_through() -> None:
    """`enabled=False` 必须真的关掉，否则压测/批量用例没有逃生门。"""
    app = RateLimitMiddleware(_ok_app, RateLimitConfig(per_minute=1, enabled=False))
    for _ in range(3):
        messages, send = _sent()
        await app(_scope("/api/v1/sessions"), None, send)
        assert messages[0]["status"] == 200