"""Turn 注册表：把「生成」从「连接」上摘下来。

三个生产级 SSE 保证全部由这一层提供：

1) **心跳** —— 订阅者在 heartbeat 秒内没等到新帧就发 ping。与上游快慢解耦：
   写在数据循环里的心跳是假心跳（LLM 首 token 慢于间隔时它根本不执行）。
2) **断线重连** —— 每帧带 `id: {turn_id}:{seq}`，重连按 Last-Event-ID 从缓冲重放，
   然后继续追直播（同一轮生成，不重花一次 LLM 钱）。
3) **断开检测** —— 连接消失只减少订阅计数；生成是否取消由宽限期 grace 裁决。
   断线瞬间不杀 LLM（网络抖动可无损续看），真走了才省钱。

WHY 生成不放响应生成器里：
- Starlette 断连时取消的是「驱动 StreamingResponse 的 task」，取消落在哪个 await 点
  不确定（可能落在 `send()` 的 drain 上）→ 生成器可能只在 GC 时才收到 GeneratorExit，
  `finally` 里的清理时机不可控；
- 心跳需要与数据循环并行；
- 重连要能「接着看」，生成器必须活在连接之外。

WHY 释放订阅用 Task.add_done_callback 而不是生成器 finally：task 结束一定会触发回调，
而生成器 `finally` 只保证「被 aclose 或正常结束」时执行。release() 做成幂等，
两条路都指向同一状态，重复调用无副作用。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Final

logger = logging.getLogger(__name__)

# 生成器产出的领域事件 (event, payload)；与 app/routes/chat.py 的 ChatStreamEvent 同构。
TurnEventFactory = Callable[[], AsyncIterator[tuple[str, Any]]]

TERMINAL_DONE: Final = "done"
TERMINAL_ERROR: Final = "error"
TERMINAL_INTERRUPTED: Final = "interrupted"

class TurnNotFound(LookupError):
    """turn 不存在或已被 TTL 回收（重连端点的 404 来源）。"""

@dataclass(slots=True, frozen=True)
class TurnFrame:
    """一帧已生成的业务数据。"""
    seq: int
    event: str
    payload: Any

class Turn:
    
    """一轮生成的状态：帧缓冲 + 订阅计数 + 生命周期裁决。

    线程模型：全部在事件循环内单线程访问，故不加锁。`_changed` 是「有新帧/已关闭」
    的广播信号，用 Event 而不是 Queue —— 多个订阅者各持游标，Queue 的「消费即消失」
    语义不适用。
    """
    def __init__(
        self,
        turn_id: str,
        *,
        session_id: str,
        user_id: str,
        max_frames: int,
        max_bytes: int,
        clock: Callable[[], float],
    ) -> None:
        self.id = turn_id
        self.session_id = session_id
        self.user_id = user_id

        self.frames: list[TurnFrame] = []
        self.closed = False
        self.terminal: str | None = None
        self.truncated = False
        self.subscribers = 0
        # None = 还有人在看；有值 = 从该时刻起无人订阅（宽限期起点）。
        self.abandoned_since: float | None = clock()
        self.closed_at: float | None = None
        self.task: asyncio.Task[None] | None = None

        self._bytes = 0
        self._max_frames = max_frames
        self._max_bytes = max_bytes
        self._clock = clock
        self._changed = asyncio.Event()

    # —— 生产者侧 ——

    def append(self, event: str, payload: Any) -> bool:
        """入缓冲并唤醒订阅者。返回 False 表示缓冲已满（调用方应停止生产）。"""
        if self.closed:
            return False
        size = _size(payload)
        if len(self.frames) >= self._max_frames or self._bytes + size > self._max_bytes:
            self._truncate()
            return False
        self.frames.append(TurnFrame(seq=len(self.frames), event=event, payload=payload))
        self._bytes += size
        self._changed.set()
        return True

    def _truncate(self) -> None:
        """缓冲上限是安全阀，不是功能：正常回答几 KB，这里只在病态输入下触发。"""
        if self.truncated:
            return
        self.truncated = True
        logger.warning("sse turn %s 帧缓冲溢出，后续帧不再入缓冲（重连将无法完整重放）", self.id)
        self._changed.set()

    def close(self, terminal: str, *, payload: dict[str, Any] | None = None) -> None:
        """收敛终态。幂等：并发路径（reaper / producer / shutdown）都可安全调用。

        `interrupted` 由本方法补一帧（生产者被取消时没机会自己 yield）；
        `done`/`error` 由业务侧自己产出，本方法不重复补。
        """
        if self.closed:
            return
        if terminal == TERMINAL_INTERRUPTED:
            self.append(TERMINAL_INTERRUPTED, payload or {"reason": "interrupted"})
        self.closed = True
        self.terminal = terminal
        self.closed_at = self._clock()
        self._changed.set()

    # —— 订阅方侧 ——

    async def wait_change(self, interval: float) -> bool:
        """等「有新帧/已关闭」；返回 False = 超时（该发心跳了）。

        WHY wait_for 安全：取消 Event.wait() 没有任何副作用。绝不能对 `__anext__`
        用 wait_for —— 那会把 CancelledError 扔进上游生成器，一次超时就打断 LLM。
        """
        try:
            await asyncio.wait_for(self._changed.wait(), interval)
        except TimeoutError:
            return False
        self._changed.clear()
        return True

def _size(payload: Any) -> int:
    """载荷字节数的近似值（缓冲上限只需量级正确，不追求精确序列化开销）。"""
    if isinstance(payload, str):
        return len(payload)
    if isinstance(payload, (bytes, bytearray)):
        return len(payload)
    return len(repr(payload))


class Subscription:
    """一次连接的读取游标。

    迭代产出 `TurnFrame`；产出 `None` 表示「该发心跳了」
    （心跳是连接层的事，不进缓冲 —— 进了缓冲就会占 seq、被重放，污染游标）。
    """

    def __init__(
        self,
        registry: TurnRegistry,
        turn: Turn,
        *,
        start_seq: int,
        heartbeat: float,
    ) -> None:
        self._registry = registry
        self._turn = turn
        self._idx = max(start_seq, 0)
        self._heartbeat = heartbeat
        self._released = False

    def __aiter__(self) -> AsyncIterator[TurnFrame | None]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[TurnFrame | None]:
        turn = self._turn
        while True:
            # 先把已有的发完（重放与直播共用这条路径，无需分支）。
            while self._idx < len(turn.frames):
                frame = turn.frames[self._idx]
                self._idx += 1
                yield frame
            if turn.closed:
                return
            # 循环不变量：每次 wait 前 frames 已排空 → clear() 的时序竞态不会丢帧
            # （即使漏掉一次唤醒，下一轮顶部的 drain 也会把帧取走）。
            if not await turn.wait_change(self._heartbeat):
                yield None

    def release(self) -> None:
        """幂等释放。可能被 done_callback 与生成器 finally 各调一次。"""
        if self._released:
            return
        self._released = True
        self._registry._on_release(self._turn)

class TurnRegistry:
    """进程级 turn 表。单 worker 部署下够用"""

    def __init__(
        self,
        *,
        ttl: float = 300.0,
        grace: float = 10.0,
        heartbeat: float = 15.0,
        max_frames: int = 4000,
        max_bytes: int = 2_000_000,
        reap_interval: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._turns: dict[str, Turn] = {}
        self._ttl = ttl
        self._grace = grace
        self._heartbeat = heartbeat
        self._max_frames = max_frames
        self._max_bytes = max_bytes
        self._reap_interval = reap_interval
        self._clock = clock
        self._reaper: asyncio.Task[None] | None = None

    # —— 生命周期 ——

    def start(
        self,
        *,
        turn_id: str | None = None,
        session_id: str,
        user_id: str,
        factory: TurnEventFactory,
    ) -> Turn:
        """开一轮：登记 + 起生产者任务。**不等第一个帧**（首 token 可能 10s 后才有）。"""
        turn = Turn(
            turn_id or uuid.uuid4().hex,
            session_id=session_id,
            user_id=user_id,
            max_frames=self._max_frames,
            max_bytes=self._max_bytes,
            clock=self._clock,
        )
        self._turns[turn.id] = turn
        turn.task = asyncio.create_task(
            self._produce(turn, factory), name=f"sse-turn:{turn.id}"
        )
        self._ensure_reaper()
        return turn

    async def _produce(self, turn: Turn, factory: TurnEventFactory) -> None:
        """生产者：只往缓冲里写，不碰任何连接。"""
        terminal = TERMINAL_DONE
        try:
            # WHY aclosing：`async for` 里 break **不会**自动关闭异步生成器，工厂里
            # 的 finally（finish_turn / _log_answer）就只能等 GC 才跑 —— 观测收尾
            # 会延迟甚至丢失。aclosing 把「退出循环」和「关闭上游」绑成一件事。
            async with contextlib.aclosing(factory()) as events:
                async for event, payload in events:
                    if not turn.append(event, payload):
                        terminal = TERMINAL_INTERRUPTED
                        break
                    if event in (TERMINAL_ERROR, TERMINAL_INTERRUPTED):
                        # 只记录终态，不 break：工厂在终态后本就 return，让它自然收尾，
                        # 免得把「关闭上游」的责任推给 aclosing 之外。
                        terminal = event
        except asyncio.CancelledError:
            # 宽限期到期 / 服务关闭：留一帧终态给可能的重连者，再让取消继续冒泡。
            turn.close(TERMINAL_INTERRUPTED, payload={"reason": "abandoned"})
            raise
        except Exception:
            logger.exception("sse turn %s 生成异常", turn.id)
            turn.append(TERMINAL_ERROR, {"code": "internal_error", "message": "服务内部错误"})
            terminal = TERMINAL_ERROR
        else:
            if terminal == TERMINAL_INTERRUPTED:
                turn.close(TERMINAL_INTERRUPTED, payload={"reason": "buffer_overflow"})
            else:
                turn.close(terminal)
        finally:
            # 兜底：任何未预期退出（含 BaseException）都不留一个永不收敛的 turn。
            if not turn.closed:
                turn.close(TERMINAL_INTERRUPTED, payload={"reason": "unknown"})

    def subscribe(self, turn_id: str, *, last_seq: int = -1) -> Subscription:
        """订阅（首次连接与重连走同一条路）。`last_seq=-1` = 从头重放。"""
        turn = self._turns.get(turn_id)
        if turn is None:
            raise TurnNotFound(turn_id)
        turn.subscribers += 1
        turn.abandoned_since = None  # 有人回来了，撤销宽限期
        return Subscription(self, turn, start_seq=last_seq + 1, heartbeat=self._heartbeat)

    def peek(self, turn_id: str) -> Turn | None:
        return self._turns.get(turn_id)

    def _on_release(self, turn: Turn) -> None:
        turn.subscribers = max(0, turn.subscribers - 1)
        if turn.subscribers == 0 and not turn.closed and turn.abandoned_since is None:
            turn.abandoned_since = self._clock()

    # —— 回收 ——

    def _ensure_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_loop(), name="sse-turn-reaper")

    async def _reap_loop(self) -> None:
        while True:
            await asyncio.sleep(self._reap_interval)
            try:
                self._reap_once()
            except Exception:  # 回收线程不能因为单个 turn 的异常而死
                logger.exception("sse turn reaper 异常")

    def _reap_once(self) -> None:
        now = self._clock()
        for turn in list(self._turns.values()):
            # 宽限期到期：无人订阅且还在跑 → 取消生成（这一步才是真的省钱）
            if (
                not turn.closed
                and turn.subscribers == 0
                and turn.abandoned_since is not None
                and now - turn.abandoned_since >= self._grace
            ):
                logger.info(
                    "sse turn %s 无订阅者超过 %.1fs，取消生成（已发 %d 帧）",
                    turn.id,
                    self._grace,
                    len(turn.frames),
                )
                if turn.task is not None and not turn.task.done():
                    turn.task.cancel()
                # 兜底收敛：即使 task 恰好已结束，也不能留下永不关闭的 turn。
                turn.close(TERMINAL_INTERRUPTED, payload={"reason": "abandoned"})
            # TTL 到期：终态缓冲无人认领 → 回收内存
            if turn.closed and turn.closed_at is not None and now - turn.closed_at >= self._ttl:
                self._turns.pop(turn.id, None)

    async def shutdown(self) -> None:
        """服务关闭：给所有在跑的轮次补一帧 `interrupted{reason:"shutdown"}`。

        进程内缓冲随进程消失，所以这主要服务「优雅关闭期间还在连着的客户端」：
        让它们收到明确终态，而不是静默断流后再去重连一个不存在的 turn。
        """
        for turn in list(self._turns.values()):
            if not turn.closed:
                turn.close(TERMINAL_INTERRUPTED, payload={"reason": "shutdown"})
        tasks = [t.task for t in self._turns.values() if t.task is not None and not t.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5.0)
        if self._reaper is not None:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reaper
            self._reaper = None
        self._turns.clear()

    def stats(self) -> dict[str, int]:
        """进程内快照：轮次数 / 未完成轮次 / 活跃订阅数（运维自检用）。

        WHY 还没接进 `/metrics`：`MetricsResponse` 是固定契约，加字段要同步改模型与
        断言；本方法先作为排障入口保留（`curl /metrics` 之外的一处旁路观察点）。
        要接的话在 `app/routes/metrics.py` 里把返回值并进响应即可。
        """
        return {
            "turns": len(self._turns),
            "open": sum(1 for t in self._turns.values() if not t.closed),
            "subscribers": sum(t.subscribers for t in self._turns.values()),
        }