"""幂等键接入验收：重放 / 指纹冲突 / 失败释放 / 非法 key / 并发占位。

覆盖文档 08 附录 §4 的四条主干：同一 key 重放不重跑、换内容 422、失败立刻可重试、
并发抢同一 key 只有一个 NEW。SSE 单独验「重放只发 session + done」。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from agent.intent.models import Intent
from shared.idempotency import IdempotencyDecision, build_idempotency_store
from tests.conftest import bearer_headers, chat_turn_messages
from tests.test_api_chat import parse_sse

CHAT_URL = "/api/v1/interactions/text"
STREAM_URL = "/api/v1/interactions/text/stream"


async def _client(app: Any, *, raise_app_exceptions: bool = True) -> AsyncClient:
    return AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions),
        base_url="http://test",
    )


def _idem_headers(key: str, user_id: str = "demo-user") -> dict[str, str]:
    return {**bearer_headers(user_id), "Idempotency-Key": key}


async def test_replay_returns_same_body_and_session(api_app_factory: Any) -> None:
    """同一 key 重放两次：响应体一致、session_id 一致、只跑一轮对话。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    try:
        headers = _idem_headers("idem-00000001")
        async with await _client(app) as client:
            r1 = await client.post(CHAT_URL, headers=headers, json={"text": "你好"})
            r2 = await client.post(CHAT_URL, headers=headers, json={"text": "你好"})
        assert r1.status_code == r2.status_code == 200
        assert r1.json()["answer"] == r2.json()["answer"]
        # 关键：不能因为重试多发一个会话
        assert r1.json()["session_id"] == r2.json()["session_id"]
    finally:
        await runtime.aclose()


async def test_same_key_different_body_is_rejected(api_app_factory: Any) -> None:
    """同 key 换请求体 → 422（客户端 bug，绝不能把上次的结果重放给这次）。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    try:
        headers = _idem_headers("idem-00000002")
        async with await _client(app) as client:
            await client.post(CHAT_URL, headers=headers, json={"text": "你好"})
            resp = await client.post(CHAT_URL, headers=headers, json={"text": "换个问题"})
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "idempotency.key_reused"
    finally:
        await runtime.aclose()


async def test_invalid_key_is_rejected(api_app_factory: Any) -> None:
    """key 形态非法 → 400，且不产生任何占位。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    try:
        async with await _client(app) as client:
            resp = await client.post(
                CHAT_URL, headers=_idem_headers("x"), json={"text": "你好"}
            )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "idempotency.key_invalid"
    finally:
        await runtime.aclose()


async def test_failure_releases_key(
    api_app_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """第一轮抛错后，同一个 key 必须能立刻重试（不能等 TTL）。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    real_chat = runtime.chat
    calls = {"n": 0}

    async def flaky_chat(**kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("llm 抖动")
        return await real_chat(**kwargs)

    monkeypatch.setattr(runtime, "chat", flaky_chat)
    try:
        headers = _idem_headers("idem-00000003")
        # raise_app_exceptions=False：要让 500 走完异常处理器变成信封，而不是在
        # ASGITransport 里被重新抛出（默认行为是 re-raise，拿不到响应）。
        async with await _client(app, raise_app_exceptions=False) as client:
            r1 = await client.post(CHAT_URL, headers=headers, json={"text": "你好"})
            r2 = await client.post(CHAT_URL, headers=headers, json={"text": "你好"})
        assert r1.status_code == 500
        assert r1.json()["error"]["code"] == "internal_error"
        # 占位已被 abort 释放：第二次是重新执行（200），而不是 409 in_progress
        assert r2.status_code == 200
        assert r2.json()["answer"] == "你好！"
    finally:
        await runtime.aclose()


async def test_stream_replay_skips_tokens(api_app_factory: Any) -> None:
    """SSE 重放：只发 session + done 两帧，answer 与首次一致。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    try:
        headers = _idem_headers("idem-00000004")
        async with await _client(app) as client:
            r1 = await client.post(STREAM_URL, headers=headers, json={"text": "你好"})
            r2 = await client.post(STREAM_URL, headers=headers, json={"text": "你好"})
        first = parse_sse(r1.text)
        second = parse_sse(r2.text)
        assert [ev for ev, _ in first] != ["session", "done"]  # 首次有 token 增量
        assert [ev for ev, _ in second] == ["session", "done"]
        assert second[-1][1]["answer"] == first[-1][1]["answer"]
        assert second[0][1]["session_id"] == first[0][1]["session_id"]
    finally:
        await runtime.aclose()


async def test_concurrent_acquire_yields_single_new(tmp_path: Path) -> None:
    """并发抢同一 key：只有一个 NEW，其余 IN_PROGRESS（主键唯一约束即仲裁点）。

    WHY 打存储层而不是打 HTTP：HTTP 层还要过 fake 图与 SSE，变量太多；
    这一条验的是「文件型 SQLite 下唯一约束真的生效」（`:memory:` 会假绿）。
    """
    store = build_idempotency_store(f"sqlite+aiosqlite:///{tmp_path / 'idem.db'}")
    await store.setup()
    try:
        results = await asyncio.gather(
            *[
                store.acquire(key="u:k-00000001", user_id="u", request_hash="h")
                for _ in range(5)
            ]
        )
    finally:
        await store.aclose()

    decisions = [decision for decision, _ in results]
    assert decisions.count(IdempotencyDecision.NEW) == 1
    assert decisions.count(IdempotencyDecision.IN_PROGRESS) == 4
