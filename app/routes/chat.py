"""交互路由：文字/语音，非流式 + SSE 流式（api.md §4/§5 前端主链路）。

只做参数校验、会话归属校验（fail-fast）与 SSE 翻译，无业务逻辑——
对话编排全部委托 `AgentRuntime.chat/chat_stream`（组合根，app 层零业务逻辑）。

SSE 事件协议：`session` → `status`/`tool`（过程轨迹，按真实执行
顺序）→ `token`（回答节点 LLM 流式生成期间的增量预览）→ `done`
（`InteractionResult`，含决策码 `phase`，回答全量权威）；图运行中断才发 `error`
帧（业务降级已在图内收敛为 `AgentResponse`，HTTP 仍 200）。token 事件经
`AgentRuntime.chat_stream` 透传，本层不做业务改写。

SSE 生产级保证：流式路由不再「一个生成器既生成又编码」，而是把一轮
拆成**生成侧**（`_turn_events` → 生产者任务，只产事件）与**连接侧**
（`_stream_response` → 订阅者，只做重放/直播/心跳）。中间隔着 `TurnRegistry` 的帧
缓冲，于是：心跳与上游快慢解耦、断线只减订阅计数（宽限期内重连可续看）、
`GET /interactions/{turn_id}/stream` 按 `Last-Event-ID` 重放。

观测（Phase C/C2）：每条路由把「会话 + 用户 + 本轮计时」绑进日志上下文
（`turn_context`），收尾记 `request.finished`。流式路由的 `turn_context` 现在绑在
**生产者任务内**（`_start_turn` 的工厂里）—— 收尾时机因此从「连接结束」变成
「生成结束」，`duration_ms` 才表达真实的生成耗时。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, Header, Query, UploadFile
from fastapi.responses import StreamingResponse

from agent.errors import SessionError
from agent.runtime import AgentRuntime
from app.asr import transcribe_audio
from app.deps import IdempotencyDep, TurnRegistryDep, get_runtime
from app.errors import INTERNAL_ERROR, APIError
from app.idempotency import (
    IDEMPOTENCY_HEADER,
    IdempotencyService,
    normalize_idempotency_key,
    request_fingerprint,
)
from app.models import InteractionResult, TextInteractionRequest
from app.request_context import (
    CODE_STREAM_ERROR,
    FIELD_SESSION_CREATED,
    FIELD_SOURCE,
    STATUS_COMPLETED,
    STATUS_ERROR,
    bind_resolved_session,
    elapsed_ms,
    finish_turn,
    turn_context,
)
from app.security import CurrentUserDep
from app.sse import decode_event_id, encode_event_id, sse_frame, sse_ping
from app.sse_turns import Subscription, Turn, TurnNotFound, TurnRegistry
from shared.logging import log_answer_generated

logger = logging.getLogger(__name__)

router = APIRouter(tags=["interactions"])

RuntimeDep = Annotated[AgentRuntime, Depends(get_runtime)]

# —— 错误码常量（asr.* 命名空间）——
ASR_AUDIO_OR_TRANSCRIPT_REQUIRED = "asr.audio_or_transcript_required"  # 400：两者皆缺
ASR_UNSUPPORTED_AUDIO_FORMAT = "asr.unsupported_audio_format"  # 415：非 PCM 格式

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # 关闭反向代理缓冲，保证帧实时到达
}

CODE_STREAM_ABORTED = "stream_aborted"
STATUS_ABORTED = "aborted"


def _validate_voice_upload(audio: UploadFile | None, transcript: str | None) -> None:
    """语音上传参数校验（路由层，不读 body）：audio 与 transcript 至少其一；非 PCM → 415。

    流式语音接口在返回 StreamingResponse **之前**调用（fail-fast 415：
    流开始后不再产生 4xx）；转写本体仍由 `app.asr.transcribe_audio` 承担。
    """
    if transcript and transcript.strip():
        return
    if audio is None:
        raise APIError(
            ASR_AUDIO_OR_TRANSCRIPT_REQUIRED,
            "audio 和 transcript 至少需要提供一个",
            status_code=400,
        )
    filename = audio.filename or "audio"
    content_type = audio.content_type or "unknown"
    suffix = Path(filename).suffix.lower()
    if suffix == ".pcm" or content_type in {"audio/pcm", "application/octet-stream"}:
        return
    raise APIError(
        ASR_UNSUPPORTED_AUDIO_FORMAT,
        (
            "当前语音接口支持 16kHz/16bit/单声道 PCM 文件；"
            f"收到文件 {filename}, content_type={content_type}"
        ),
        status_code=415,
    )


async def _resolve_session(runtime: AgentRuntime, user_id: str, session_id: str | None) -> str:
    """发号（缺省自动创建）+ 归属强校验（fail-fast），并把会话绑进日志上下文。

    必须在返回 StreamingResponse 之前完成：流开始后不再产生 4xx。

    WHY 顺带 `bind_resolved_session`：入口中间件早于本函数执行（那时还不知道会话 id），
    绑定后本请求内所有日志/事件都带 `session=`，中间件的 `request.finished` 也能带上
    —— 否则「按会话排查」在入口事件上直接断链。
    """
    sid = session_id or (await runtime.sessions.create(user_id=user_id)).session_id
    await runtime.sessions.resolve(user_id=user_id, session_id=sid)
    bind_resolved_session(sid, user_id=user_id)
    return sid


def _result_fields(result: InteractionResult, *, created: bool) -> dict[str, Any]:
    """交互收尾事件字段（非流式路由）：回答摘要 + 决策码 + 引用/工具计数。

    WHY 记计数而不记内容：`answer.generated` 已按「len + sha256」记了回答体，
    此处只补「这轮用了多少引用/工具」—— 计数是聚合统计的输入，内容不是。
    """
    return {
        FIELD_SOURCE: result.source,
        FIELD_SESSION_CREATED: created,
        "phase": result.phase.value,
        "citations": len(result.citations),
        "tools": len(result.tool_trace),
    }


def _log_answer(result: InteractionResult, *, duration_ms: int) -> None:
    """记 `answer.generated`（回答体只留 len + sha256，禁止原文进日志）。"""
    log_answer_generated(
        logger,
        answer=result.answer,
        finished_reason=result.finished_reason,
        duration_ms=duration_ms,
        phase=result.phase.value,
        citations=len(result.citations),
        tools=len(result.tool_trace),
    )


async def _safe_complete(
    idem: IdempotencyService, *, key: str, user_id: str, result: InteractionResult
) -> None:
    """幂等收尾（成功路径）：失败只记日志。

    WHY 不抛：缓存没写进去的后果只是「这次重试会再跑一轮」，而抛出会把一个
    已经成功的回答变成 500 —— 用副作用去否决主结果，方向反了。
    """
    try:
        await idem.complete(key=key, user_id=user_id, response=result.model_dump(mode="json"))
    except Exception as exc:
        logger.warning("幂等完成写入失败（不影响本次响应）：%s", exc)


async def _safe_abort(idem: IdempotencyService, *, key: str, user_id: str) -> None:
    """幂等收尾（失败路径）：必须尽力释放，否则客户端要等 TTL 才能重试。"""
    try:
        await idem.abort(key=key, user_id=user_id)
    except Exception as exc:
        logger.warning("幂等占位释放失败：%s", exc)


def _replay_sse(cached: dict[str, Any]) -> StreamingResponse:
    """幂等重放：只发 `session` + `done` 两帧，前端拿到的仍是一条合法 SSE。

    WHY 不发 token 帧：那些增量在首次执行时已经推过一遍，重放再推一遍等于把
    同一段回答重复打给用户；`done` 里的 `answer` 是全量权威，前端按它渲染即可。
    """

    async def replay() -> Any:
        yield sse_frame("session", {"session_id": cached["session_id"]})
        yield sse_frame("done", cached)

    return StreamingResponse(replay(), media_type="text/event-stream", headers=SSE_HEADERS)


async def _resolve_input(
    audio: UploadFile | None,
    transcript: str | None,
    *,
    body_text: str,
    source: str,
) -> str:
    """取本轮输入文本：text 路由直用请求体；voice 路由走 ASR（transcript 优先）。"""
    if source == "text":
        return body_text
    return await transcribe_audio(audio, transcript=transcript)


#  生成侧（生产者）


async def _turn_events(
    *,
    runtime: AgentRuntime,
    user_id: str,
    session_id: str,
    source: Literal["text", "voice"],
    created: bool,
    body_text: str,
    idem: IdempotencyService,
    idem_key: str | None,
    audio: UploadFile | None = None,
    transcript: str | None = None,
) -> AsyncIterator[tuple[str, Any]]:
    """一轮对话的事件源：**只产事件，不碰连接**。

    由 `TurnRegistry` 的生产者任务驱动，所以它的生命周期等于「生成」而非「连接」：
    客户端断线不会让这里提前收尾（宽限期内仍在跑），重连只是换个订阅者。

    收尾（观测 + 幂等）必须落在这里的 `finally`，而不是连接侧的 `finally` ——
    连接断开时生成可能还在继续，此刻收尾会让随后重试的请求重烧一次 LLM。
    """
    started = time.perf_counter()
    status: str = STATUS_COMPLETED
    code: str | None = None
    result: InteractionResult | None = None
    try:
        text = await _resolve_input(audio, transcript, body_text=body_text, source=source)
        async for event, payload in runtime.chat_stream(
            user_id=user_id, session_id=session_id, text=text
        ):
            if event == "done":
                # 契约适配（本层唯一业务点）：AgentResponse → InteractionResult。
                payload = InteractionResult.from_response(
                    payload, user_id=user_id, source=source, input_text=text
                )
                result = payload
            yield event, payload
    except (APIError, SessionError) as exc:  # ASR 边界错误 / 会话归属错误 → error 帧
        status, code = STATUS_ERROR, exc.code
        yield "error", {"code": exc.code, "message": exc.message}
    except asyncio.CancelledError:
        # 宽限期到期 / 服务关闭：这一轮确实没产出，占位必须释放（否则 TTL 内同一
        # key 不能重试）。取消继续冒泡，保持生产者任务的取消语义完整。
        status, code = STATUS_ABORTED, CODE_STREAM_ABORTED
        raise
    except Exception as exc:  # 图运行中断：error 帧 + 日志留痕
        logger.exception("%s_stream 运行异常: %s", source, exc)
        status, code = STATUS_ERROR, CODE_STREAM_ERROR
        yield "error", {"code": INTERNAL_ERROR, "message": "服务内部错误"}
    finally:
        duration = elapsed_ms(started)
        if result is not None:
            _log_answer(result, duration_ms=duration)
        finish_turn(
            status=status,
            duration_ms=duration,
            code=code,
            **{
                FIELD_SOURCE: source,
                FIELD_SESSION_CREATED: created,
                # 决策码与终态原因（无 result 时为 None，交由事件表的 NULL 表达）。
                "phase": result.phase.value if result is not None else None,
                "finished_reason": result.finished_reason if result is not None else None,
                "citations": len(result.citations) if result is not None else 0,
                "tools": len(result.tool_trace) if result is not None else 0,
            },
        )
        # 幂等收尾放在观测收尾**之后**：观测是底线，不能被 DB 抖动拖住。
        if idem_key is not None:
            if result is not None:
                await _safe_complete(idem, key=idem_key, user_id=user_id, result=result)
            else:
                await _safe_abort(idem, key=idem_key, user_id=user_id)


#  连接侧（订阅者）


def _release_when_task_done(sub: Subscription) -> None:
    """把订阅释放绑在「驱动响应的 task」上，而不是生成器的 `finally`。

    依据：Starlette 断连时取消的是 task，CancelledError 可能停在生成器外面
    （例如 `send()` 内部的 `flow.drain()`），此时生成器要等 GC 才收到 GeneratorExit，
    `finally` 里的清理时机不可控。task 的 done_callback 与取消落点无关，一定会触发。
    """
    task = asyncio.current_task()
    if task is not None:
        task.add_done_callback(lambda _t: sub.release())


def _stream_response(
    *,
    registry: TurnRegistry,
    turn: Turn,
    last_seq: int,
    resumed: bool,
) -> StreamingResponse:
    """把一条订阅渲染成 SSE 响应（首次连接与重连共用同一条路径）。"""

    async def body() -> AsyncIterator[str]:
        try:
            sub = registry.subscribe(turn.id, last_seq=last_seq)
        except TurnNotFound:
            # 极窄窗口：路由校验通过后被 TTL 回收。给明确终态而不是 500。
            yield sse_frame("eof", {"reason": "turn_expired"})
            return
        _release_when_task_done(sub)
        try:
            if resumed:
                # 元信息帧：不带 id，不占游标。
                yield sse_frame(
                    "resume",
                    {"turn_id": turn.id, "from_seq": last_seq + 1, "live": not turn.closed},
                )
            async for frame in sub:
                if frame is None:
                    # 时间驱动的心跳：与上游快慢无关（`None` 是「该发心跳了」的哨兵）。
                    yield sse_ping()
                else:
                    yield sse_frame(
                        frame.event,
                        frame.payload,
                        event_id=encode_event_id(turn.id, frame.seq),
                    )
        finally:
            sub.release()  # 兜底（幂等）：正常结束 / 异常 / GeneratorExit 都会走到

    return StreamingResponse(body(), media_type="text/event-stream", headers=SSE_HEADERS)


#  起一轮


def _start_turn(
    *,
    registry: TurnRegistry,
    runtime: AgentRuntime,
    user_id: str,
    session_id: str,
    source: Literal["text", "voice"],
    created: bool,
    body_text: str,
    idem: IdempotencyService,
    idem_key: str | None,
    audio: UploadFile | None = None,
    transcript: str | None = None,
) -> StreamingResponse:
    """登记一轮并返回订阅流（text / voice 共用）。

    WHY 传工厂而不是直接传协程：注册表在**生产者任务里**才调用它，`turn_context`
    于是在生产者任务内生效（contextvars 随 `create_task` 复制），流内日志才不会丢
    session/user —— 若在路由层绑，绑的是请求任务，生产者任务拿不到（旧实现正是
    在流内重绑一次才补上这个缺口）。
    """
    turn_id = uuid.uuid4().hex

    async def factory() -> AsyncIterator[tuple[str, Any]]:
        with turn_context(session_id=session_id, user_id=user_id):
            # 首帧携带 turn_id：客户端断线后靠它调重连端点。
            yield "session", {"session_id": session_id, "turn_id": turn_id}
            if source == "voice":
                yield (
                    "status",
                    {
                        "status": "listening",
                        "tool_name": None,
                        "message": "正在识别语音",
                    },
                )
            # WHY 再包一层 aclosing：`_produce` 在缓冲溢出时会 break，注册表只关得掉
            # 本生成器；内层 `_turn_events` 若不被显式关闭，它的 finally（幂等收尾）
            # 就只能等 GC —— 与注册表里那条 aclosing 是同一个道理。
            async with aclosing(
                _turn_events(
                    runtime=runtime,
                    user_id=user_id,
                    session_id=session_id,
                    source=source,
                    created=created,
                    body_text=body_text,
                    idem=idem,
                    idem_key=idem_key,
                    audio=audio,
                    transcript=transcript,
                )
            ) as events:
                async for item in events:
                    yield item

    turn = registry.start(
        turn_id=turn_id,
        session_id=session_id,
        user_id=user_id,
        factory=factory,
    )
    return _stream_response(registry=registry, turn=turn, last_seq=-1, resumed=False)


@router.post("/interactions/text", response_model=InteractionResult)
async def text_interaction(
    body: TextInteractionRequest,
    runtime: RuntimeDep,
    user: CurrentUserDep,
    idem: IdempotencyDep,
    idem_key: Annotated[str | None, Header(alias=IDEMPOTENCY_HEADER)] = None,
) -> InteractionResult:
    """文本交互（非流式）：返回 InteractionResult（联调/调试用）。

    幂等（08 附录 §4）：`Idempotency-Key` 存在时，同一 key 的重放不再跑一轮对话，
    直接返回首次的响应体。**判定必须先于 `_resolve_session`** —— 否则重试会额外
    发一个会话号，前端会话列表里多出一条永远为空的对话。
    """
    user_id = user.user_id
    key = normalize_idempotency_key(idem_key)
    if key is not None:
        cached = await idem.begin(
            key=key,
            user_id=user_id,
            fingerprint=request_fingerprint(
                source="text", session_id=body.session_id, text=body.text
            ),
        )
        if cached is not None:
            return InteractionResult.model_validate(cached)

    try:
        session_id = await _resolve_session(runtime, user_id, body.session_id)
        started = time.perf_counter()
        with turn_context(session_id=session_id, user_id=user_id):
            try:
                resp = await runtime.chat(user_id=user_id, session_id=session_id, text=body.text)
            except BaseException as exc:  # 含 CancelledError：收尾事件在异常路径同样要落
                finish_turn(
                    status=STATUS_ERROR,
                    duration_ms=elapsed_ms(started),
                    code=CODE_STREAM_ERROR,
                    error=type(exc).__name__,
                )
                raise
            result = InteractionResult.from_response(
                resp, user_id=user_id, source="text", input_text=body.text
            )
            duration = elapsed_ms(started)
            _log_answer(result, duration_ms=duration)
            finish_turn(
                status=STATUS_COMPLETED,
                duration_ms=duration,
                **_result_fields(result, created=body.session_id is None),
            )
    except BaseException:
        # 任何失败都释放占位：LLM 抖动不该让客户端在 5 分钟内都不能重试同一 key。
        if key is not None:
            await _safe_abort(idem, key=key, user_id=user_id)
        raise

    if key is not None:
        await _safe_complete(idem, key=key, user_id=user_id, result=result)
    return result


@router.post("/interactions/text/stream")
async def text_stream(
    body: TextInteractionRequest,
    runtime: RuntimeDep,
    user: CurrentUserDep,
    registry: TurnRegistryDep,
    idem: IdempotencyDep,
    idem_key: Annotated[str | None, Header(alias=IDEMPOTENCY_HEADER)] = None,
) -> StreamingResponse:
    """文本交互（SSE 流式，前端主接口）。"""
    user_id = user.user_id
    key = normalize_idempotency_key(idem_key)
    if key is not None:
        cached = await idem.begin(
            key=key,
            user_id=user_id,
            fingerprint=request_fingerprint(
                source="text", session_id=body.session_id, text=body.text
            ),
        )
        if cached is not None:
            return _replay_sse(cached)

    try:
        session_id = await _resolve_session(runtime, user_id, body.session_id)
    except BaseException:
        if key is not None:
            await _safe_abort(idem, key=key, user_id=user_id)
        raise
    return _start_turn(
        registry=registry,
        runtime=runtime,
        user_id=user_id,
        session_id=session_id,
        source="text",
        created=body.session_id is None,
        body_text=body.text,
        idem=idem,
        idem_key=key,
    )


@router.get("/interactions/{turn_id}/stream")
async def resume_stream(
    turn_id: str,
    user: CurrentUserDep,
    registry: TurnRegistryDep,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    last_event_id_q: Annotated[str | None, Query(alias="last_event_id")] = None,
) -> StreamingResponse:
    """断线重连：按 Last-Event-ID 从缓冲重放，并继续追同一轮生成。

    WHY 独立 GET 端点而不是「重发 POST」：
    - POST 重发会重新跑一遍 LLM（真金白银），语义上也是「新一轮」；
    - 浏览器原生 EventSource 只能发 GET，将来若改用它（cookie 鉴权）无需改协议；
    - GET 幂等，中间层重试无害。

    鉴权：归属不符一律 404（不是 403）—— 避免通过状态码枚举别人的 turn_id。
    """
    turn = registry.peek(turn_id)
    if turn is None or turn.user_id != user.user_id:
        raise APIError("sse.turn_not_found", "该轮对话已结束或不存在", status_code=404)

    # 头优先，查询参数兜底（部分网关会剥离自定义头；原生 EventSource 也只能用参数）。
    header_turn_id, seq = decode_event_id(last_event_id or last_event_id_q)
    if header_turn_id is not None and header_turn_id != turn_id:
        seq = -1  # 游标属于别的 turn：从头重放，不跨轮复用
    return _stream_response(registry=registry, turn=turn, last_seq=seq, resumed=True)


@router.post("/interactions/voice", response_model=InteractionResult)
async def voice_interaction(
    runtime: RuntimeDep,
    user: CurrentUserDep,
    idem: IdempotencyDep,
    audio: Annotated[UploadFile | None, File()] = None,
    transcript: Annotated[str | None, Form()] = None,
    session_id: Annotated[str | None, Form()] = None,
    idem_key: Annotated[str | None, Header(alias=IDEMPOTENCY_HEADER)] = None,
) -> InteractionResult:
    """语音交互（非流式，multipart）：ASR 转写 → Agent，返回 InteractionResult。"""
    user_id = user.user_id
    key = normalize_idempotency_key(idem_key)
    if key is not None:
        cached = await idem.begin(
            key=key,
            user_id=user_id,
            # WHY 用 transcript / filename 而不是音频字节：算内容 hash 要把 body
            # 多读一遍（multipart 已解析过一次），代价远大于收益。
            fingerprint=request_fingerprint(
                source="voice",
                session_id=session_id,
                transcript=transcript,
                filename=audio.filename if audio else None,
            ),
        )
        if cached is not None:
            return InteractionResult.model_validate(cached)

    try:
        sid = await _resolve_session(runtime, user_id, session_id)
        started = time.perf_counter()
        with turn_context(session_id=sid, user_id=user_id):
            try:
                text = await transcribe_audio(audio, transcript=transcript)
                resp = await runtime.chat(user_id=user_id, session_id=sid, text=text)
            except (APIError, SessionError) as exc:
                finish_turn(
                    status=STATUS_ERROR,
                    duration_ms=elapsed_ms(started),
                    code=exc.code,
                    **{FIELD_SOURCE: "voice", FIELD_SESSION_CREATED: session_id is None},
                )
                raise
            result = InteractionResult.from_response(
                resp, user_id=user_id, source="voice", input_text=text
            )
            duration = elapsed_ms(started)
            _log_answer(result, duration_ms=duration)
            finish_turn(
                status=STATUS_COMPLETED,
                duration_ms=duration,
                **_result_fields(result, created=session_id is None),
            )
    except BaseException:
        if key is not None:
            await _safe_abort(idem, key=key, user_id=user_id)
        raise

    if key is not None:
        await _safe_complete(idem, key=key, user_id=user_id, result=result)
    return result


@router.post("/interactions/voice/stream")
async def voice_stream(
    runtime: RuntimeDep,
    user: CurrentUserDep,
    registry: TurnRegistryDep,
    idem: IdempotencyDep,
    audio: Annotated[UploadFile | None, File()] = None,
    transcript: Annotated[str | None, Form()] = None,
    session_id: Annotated[str | None, Form()] = None,
    idem_key: Annotated[str | None, Header(alias=IDEMPOTENCY_HEADER)] = None,
) -> StreamingResponse:
    """语音交互（SSE 流式）：ASR 在流内（流首发 listening 提示「识别中」），
    随后 status/tool/done 事件与文本流式完全一致（共用 `_start_turn`）。"""
    user_id = user.user_id
    # 格式前置校验（不读 body）：非 PCM → 415 fail-fast，流开始后不再产生 4xx。
    # WHY 放在占位之前：参数不合法不该消耗幂等配额，否则客户端修好参数后要等 TTL。
    _validate_voice_upload(audio, transcript)

    key = normalize_idempotency_key(idem_key)
    if key is not None:
        cached = await idem.begin(
            key=key,
            user_id=user_id,
            fingerprint=request_fingerprint(
                source="voice",
                session_id=session_id,
                transcript=transcript,
                filename=audio.filename if audio else None,
            ),
        )
        if cached is not None:
            return _replay_sse(cached)

    try:
        sid = await _resolve_session(runtime, user_id, session_id)
    except BaseException:
        if key is not None:
            await _safe_abort(idem, key=key, user_id=user_id)
        raise
    return _start_turn(
        registry=registry,
        runtime=runtime,
        user_id=user_id,
        session_id=sid,
        source="voice",
        created=session_id is None,
        body_text="",
        idem=idem,
        idem_key=key,
        audio=audio,
        transcript=transcript,
    )
