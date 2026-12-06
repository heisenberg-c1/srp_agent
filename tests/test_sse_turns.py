"""SSE 生产级保证（08 附录 A）：注册表单元测试 + 重连端点接口测试。

分两层：
- **注册表层**（不启 HTTP）：心跳节奏、按游标重放、宽限期取消、幂等释放、未知 turn；
- **接口层**（ASGITransport）：首帧带 turn_id、按 `Last-Event-ID` 重连、归属校验 404。

WHY 断连本身不在这里测：`httpx.ASGITransport` 不走 socket，不会产生 `http.disconnect`，
「断线后上游被取消」必须对真实 uvicorn 验证（见 08 附录 A §7.3）。
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from agent.intent.models import Intent
from app.sse_turns import TERMINAL_INTERRUPTED, TurnNotFound, TurnRegistry
from tests.conftest import bearer_headers, chat_turn_messages

STREAM_URL = "/api/v1/interactions/text/stream"


def _parse_sse(body: str) -> list[tuple[str, str | None, dict[str, Any]]]:
    """解析帧 → [(event, id, data), ...]；跳过 ping（无 id，载荷只有时间戳）。"""
    frames: list[tuple[str, str | None, dict[str, Any]]] = []
    for raw in body.split("\n\n"):
        if not raw.strip():
            continue
        ev = re.search(r"^event: (.+)$", raw, re.M)
        fid = re.search(r"^id: (.+)$", raw, re.M)
        data = re.search(r"^data: (.+)$", raw, re.M)
        assert ev is not None and data is not None, f"非法 SSE 帧: {raw!r}"
        frames.append((ev.group(1), fid.group(1) if fid else None, json.loads(data.group(1))))
    return frames


# ---------------------------------------------------------------- 注册表层


async def test_heartbeat_emitted_while_producer_idle() -> None:
    """上游静默期必须有心跳：这是「写在数据循环里」的心跳做不到的事。"""
    reg = TurnRegistry(heartbeat=0.05, grace=10, ttl=10)

    async def factory() -> Any:
        await asyncio.sleep(0.3)  # 模拟 LLM 首 token 慢
        yield "done", {"ok": True}

    turn = reg.start(session_id="s", user_id="u", factory=factory)
    sub = reg.subscribe(turn.id)
    items: list[Any] = []
    agen = sub.__aiter__()
    try:
        while len(items) < 3:
            items.append(await anext(agen))
    finally:
        await agen.aclose()
        sub.release()
    assert all(item is None for item in items), "静默期应全是心跳哨兵"
    await reg.shutdown()


async def test_ping_never_enters_buffer() -> None:
    """心跳不进缓冲：进了就会占 seq、被重放，污染游标。"""
    reg = TurnRegistry(heartbeat=0.02, grace=10, ttl=10)

    async def factory() -> Any:
        await asyncio.sleep(0.1)
        yield "token", {"delta": "a"}

    turn = reg.start(session_id="s", user_id="u", factory=factory)
    sub = reg.subscribe(turn.id)
    agen = sub.__aiter__()
    await anext(agen)  # 至少走一轮心跳
    await agen.aclose()
    sub.release()
    assert all(frame.event != "ping" for frame in turn.frames)
    assert [f.seq for f in turn.frames] == list(range(len(turn.frames))), "seq 必须无洞"
    await reg.shutdown()


async def test_resume_replays_after_last_event_id() -> None:
    """last_seq=1 → 从 seq=2 开始重放，已收到的不重复发。"""
    reg = TurnRegistry(heartbeat=0.05, grace=10, ttl=10)

    async def factory() -> Any:
        for i in range(4):
            yield "token", {"delta": str(i)}
        yield "done", {"ok": True}

    turn = reg.start(session_id="s", user_id="u", factory=factory)
    await asyncio.sleep(0.1)  # 让生产者跑完
    sub = reg.subscribe(turn.id, last_seq=1)
    agen = sub.__aiter__()
    seqs = []
    try:
        async for frame in agen:
            if frame is not None:
                seqs.append(frame.seq)
    finally:
        await agen.aclose()
        sub.release()
    assert seqs == [2, 3, 4], f"应从 seq=2 起重放，实际 {seqs}"
    await reg.shutdown()


async def test_abandoned_turn_cancelled_after_grace() -> None:
    """无人订阅超过 grace → 生产者被取消（「省钱」的实际动作）。"""
    reg = TurnRegistry(heartbeat=0.05, grace=0.15, ttl=10, reap_interval=0.02)
    cancelled: list[bool] = []

    async def factory() -> Any:
        try:
            for i in range(50):
                await asyncio.sleep(0.05)
                yield "token", {"delta": str(i)}
        finally:
            cancelled.append(True)

    turn = reg.start(session_id="s", user_id="u", factory=factory)
    sub = reg.subscribe(turn.id)
    agen = sub.__aiter__()
    await anext(agen)
    await agen.aclose()
    sub.release()
    assert turn.subscribers == 0

    await asyncio.sleep(0.5)
    assert cancelled, "宽限期到期后上游必须被取消"
    assert turn.closed and turn.terminal == TERMINAL_INTERRUPTED
    await reg.shutdown()


async def test_release_is_idempotent() -> None:
    """done_callback 与生成器 finally 各调一次，订阅计数不能扣成负数。"""
    reg = TurnRegistry(heartbeat=0.05, grace=10, ttl=10)

    async def factory() -> Any:
        yield "done", {}

    turn = reg.start(session_id="s", user_id="u", factory=factory)
    sub = reg.subscribe(turn.id)
    sub.release()
    sub.release()
    assert turn.subscribers == 0
    await reg.shutdown()


async def test_unknown_turn_raises() -> None:
    reg = TurnRegistry()
    with pytest.raises(TurnNotFound):
        reg.subscribe("nope")
    await reg.shutdown()


async def test_release_fires_when_response_task_dies() -> None:
    """断连检测的核心：释放绑在 task 的 done_callback 上，与取消落点无关。

    模拟 Starlette 取消「驱动 StreamingResponse 的 task」：生成器可能还挂在 yield
    上（只在 GC 时才收到 GeneratorExit），但 task 的 done_callback 一定会触发。
    """
    from app.routes.chat import _release_when_task_done

    reg = TurnRegistry(heartbeat=0.05, grace=10, ttl=10)

    async def factory() -> Any:
        for i in range(100):
            await asyncio.sleep(0.05)
            yield "token", {"delta": str(i)}

    turn = reg.start(session_id="s", user_id="u", factory=factory)
    sub = reg.subscribe(turn.id)
    assert turn.subscribers == 1

    async def driver() -> None:
        _release_when_task_done(sub)
        await asyncio.sleep(10)  # 模拟「流还在挂着」

    task = asyncio.create_task(driver())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)  # 让 done_callback 跑
    assert turn.subscribers == 0, "task 结束后订阅计数必须归零"
    await reg.shutdown()


async def test_ping_frame_carries_no_id() -> None:
    """心跳不得带 id：带了就会推进客户端游标，重放会越过断线瞬间的业务帧。"""
    from app.sse import sse_ping

    assert "id:" not in sse_ping(ts_ms=1)
    assert sse_ping(ts_ms=1).startswith("event: ping\ndata: ")


# ---------------------------------------------------------------- 接口层


async def _client(app: Any) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_stream_first_frame_carries_turn_id(api_app_factory: Any) -> None:
    """首帧必须带 turn_id，否则客户端断线后无从重连。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    try:
        async with await _client(app) as client:
            resp = await client.post(STREAM_URL, headers=bearer_headers(), json={"text": "你好"})
        frames = _parse_sse(resp.text)
        assert frames[0][0] == "session"
        assert frames[0][2]["turn_id"], "session 帧缺 turn_id"
        assert frames[-1][0] == "done"
    finally:
        await app.state.sse_turns.shutdown()
        await runtime.aclose()


async def test_resume_endpoint_replays_from_cursor(api_app_factory: Any) -> None:
    """重连带 Last-Event-ID → 先回 resume 元信息帧，再从该游标之后重放。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    try:
        async with await _client(app) as client:
            first = await client.post(STREAM_URL, headers=bearer_headers(), json={"text": "你好"})
            frames = _parse_sse(first.text)
            turn_id = frames[0][2]["turn_id"]
            first_id = frames[0][1]  # 首帧（session, seq=0）的游标

            resumed = await client.get(
                f"/api/v1/interactions/{turn_id}/stream",
                headers={**bearer_headers(), "Last-Event-ID": first_id},
            )
        assert resumed.status_code == 200
        replay = _parse_sse(resumed.text)
        assert replay[0][0] == "resume"
        assert replay[0][1] is None, "resume 帧不带 id，不占游标"
        seqs = [int(fid.rsplit(":", 1)[1]) for _, fid, _ in replay[1:] if fid]
        assert seqs == list(range(1, len(seqs) + 1)), f"应从 seq=1 起连续重放，实际 {seqs}"
        assert replay[-1][0] == "done"
    finally:
        await app.state.sse_turns.shutdown()
        await runtime.aclose()


async def test_resume_unknown_turn_404(api_app_factory: Any) -> None:
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "hi"))
    try:
        async with await _client(app) as client:
            resp = await client.get(
                "/api/v1/interactions/deadbeef/stream", headers=bearer_headers()
            )
        assert resp.status_code == 404
    finally:
        await app.state.sse_turns.shutdown()
        await runtime.aclose()


async def test_resume_other_user_404(api_app_factory: Any) -> None:
    """归属不符一律 404（不是 403）—— 避免用状态码枚举别人的 turn_id。"""
    app, runtime = await api_app_factory(chat_turn_messages(Intent.CHAT, "你好！"))
    try:
        async with await _client(app) as client:
            first = await client.post(STREAM_URL, headers=bearer_headers(), json={"text": "你好"})
            turn_id = _parse_sse(first.text)[0][2]["turn_id"]
            resp = await client.get(
                f"/api/v1/interactions/{turn_id}/stream",
                headers=bearer_headers("another-user"),
            )
        assert resp.status_code == 404
    finally:
        await app.state.sse_turns.shutdown()
        await runtime.aclose()
