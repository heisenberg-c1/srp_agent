"""FastAPI 应用工厂：lifespan 装配 AgentRuntime、挂中间件/异常处理器/路由。

Windows 注意：`ensure_selector_event_loop()` 必须在任何事件循环创建之前调用，
放本模块导入期=——漏掉它 Postgres 异步连接会报
`Psycopg cannot use the 'ProactorEventLoop'`（纯 SQLite memory 路径不受影响）。

日志：配置统一经 `shared.logging`（与 3 个 MCP 服务同一 formatter / 脱敏 / 关联标识口径）；
`RequestContextMiddleware` 在入口注入 `X-Request-Id`，使 api→agent→MCP 全链路可 grep。

事件落库（C5）：`EventStoreSink` 订阅结构化事件、带外批量写 `interaction_events`
（不阻塞请求）；`/api/v1/logs/recent` 与 sink 共享同一仓库实例，故接口读到的事件与
stdout 日志是同一份事实。

指标（Phase D）：`MetricsRegistry` 订阅**同一条事件总线**、在内存里折叠成计数与分布
（`/metrics`）—— 与事件字段同名同源，不引入第二套口径。

根 `main.py` 仅 re-export 本模块的 `app`（保持 `uvicorn main:app` 兼容）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from agent.memory import wait_pending_saves
from agent.runtime import AgentRuntime
from agent.share.eventloop import ensure_selector_event_loop
from app.a2a import routes as a2a
from app.errors import register_exception_handlers
from app.idempotency import IdempotencyService
from app.metrics import MetricsRegistry
from app.ratelimit import RateLimitConfig, RateLimitMiddleware
from app.request_context import REQUEST_ID_HEADER_OUT, RequestContextMiddleware
from app.routes import auth, chat, health, logs, metrics, sessions
from app.security import ensure_jwt_configured
from app.sse_turns import TurnRegistry
from settings import get_settings
from shared.db import dispose_all, get_engine, get_no_pool_engine
from shared.events_sink import EventStoreSink, build_event_sink
from shared.events_store import EventRepository
from shared.idempotency import DEV_IDEMPOTENCY_DSN, IdempotencyStore, build_idempotency_store
from shared.logging import (
    LoggingConfig,
    ServiceName,
    configure_logging,
    subscribe_events,
    unsubscribe_events,
)

# Windows：psycopg 异步需 SelectorEventLoop，须在 uvicorn 建 loop 之前设置（模块导入期）。
ensure_selector_event_loop()

# 允许外部携带/读取的关联头：CORS 下不回 expose，前端就拿不到 trace_id 去对日志。
_REQUEST_ID_HEADERS = ["X-Request-Id"]


def create_app(
    *,
    runtime: AgentRuntime | None = None,
    event_repository: EventRepository | None = None,
    event_sink: EventStoreSink | None = None,
    idempotency_store: IdempotencyStore | None = None,
) -> FastAPI:
    """应用工厂。

    `runtime` / `event_repository` / `idempotency_store` 供测试注入（fake 组合根 /
    隔离库 / 隔离幂等表）；生产传 None 由本函数按 DSN 装配事件存储与幂等存储、
    由 lifespan 装配 runtime。
    """
    settings = get_settings()
    # 事件存储装配（进程级单例）：按 DSN 裁决 dev=SQLite memory / prod=Postgres。
    # 仓库在此（而非 lifespan）构造并挂到 app.state：路由（读）与 sink（写）必须共享
    # 同一实例，SQLite memory 下各建一份会得到两个互不相见的库。
    if event_repository is not None:
        sink = event_sink or EventStoreSink(event_repository)
        repository = event_repository
    elif event_sink is not None:
        repository = event_sink.repository
    else:
        # dev 无 DSN 时传 None：让仓库自建内存引擎并自己释放（注入的话没人能关它）。
        event_engine = get_no_pool_engine(settings.database_url) if settings.database_url else None
        sink, repository = build_event_sink(settings.database_url, engine=event_engine)
    app_state_event_repository = repository
    app_state_event_sink = sink
    # 幂等键存储（进程级）：与业务同库，用**共享池**（请求主循环内使用，
    # 不像事件 sink 那样跨线程，无需 NullPool）。
    # 无 DSN 时回落到 DEV_IDEMPOTENCY_DSN（文件型 SQLite）而不是 `:memory:` ——
    # `:memory:` 的 StaticPool 会让并发抢占失效（见 shared/idempotency.py 的 WHY）。
    if idempotency_store is not None:
        idem_store = idempotency_store
    elif settings.idempotency_enabled:
        idem_dsn = (
            settings.database_url.get_secret_value() if settings.database_url else None
        ) or DEV_IDEMPOTENCY_DSN
        idem_store = build_idempotency_store(
            idem_dsn,
            engine=get_engine(idem_dsn),  # 共享池：边际成本 0，由 dispose_all 统一释放
            ttl_s=settings.idempotency_ttl_s,
        )
    else:
        idem_store = None
    app_state_idempotency = IdempotencyService(idem_store)
    # 指标注册表（进程级）：与事件 sink 吃同一条事件总线（口径同源，见 app/metrics.py）。
    app_state_metrics = MetricsRegistry(service=ServiceName.API)
    # SSE 轮次注册表（进程级）：心跳 / 断线重连 / 断开检测三项保证都靠它（08 附录 A）。
    # 在此（而非 lifespan）构造：与 event_repository / metrics / idempotency 同一口径
    # —— 路由依赖必须在不跑 lifespan 的场景（测试、脚本）也能取到实例；lifespan 只
    # 负责关闭时收敛在跑的轮次。注册表内部无 IO，构造不需要事件循环（生产者任务与
    # 回收器都是首次 `start()` 时才 `create_task`）。
    app_state_sse_turns = TurnRegistry(
        ttl=settings.sse_turn_ttl_seconds,
        grace=settings.sse_grace_seconds,
        heartbeat=settings.sse_heartbeat_seconds,
        max_frames=settings.sse_turn_max_frames,
        max_bytes=settings.sse_turn_max_bytes,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # 建表（幂等）+ 启动带外写线程 + 订阅事件：装配期完成，避免首个请求时踩空表。
        await app_state_event_repository.setup()
        if idem_store is not None:
            await idem_store.setup()  # 建表（Postgres 由 Alembic 负责，这里是 no-op）
        subscribe_events(app_state_event_sink.send)
        subscribe_events(app_state_metrics.observe)
        app_state_event_sink.start()
        app.state.runtime = runtime or await AgentRuntime.create()
        try:
            yield
        finally:
            # 顺序：先排干带外记忆保存，再排干事件 sink（含排空队列），最后关 runtime。
            # WHY sink 在 runtime 之前关：runtime.aclose() 自身会产生事件（关闭路径也要
            # 可观测），队列必须先还活着，否则最后一批事件被丢。
            await wait_pending_saves()
            await app.state.sse_turns.shutdown()
            await app.state.runtime.aclose()
            await app_state_event_sink.aclose()
            # 注销订阅：监听器注册表是**进程级全局**的，残留会让下一个 app（测试/重启）
            # 继续把事件写进已关停的注册表（与 sink 同一口径）。
            unsubscribe_events(app_state_metrics.observe)
            # 统一释放共享引擎（私有引擎由各仓库 aclose 释放，两者职责不重叠）。
            await dispose_all()

    # 日志单点配置：service=api（事件按进程归属），格式/级别来自 LOG_* 环境项。
    configure_logging(LoggingConfig.from_settings(settings, service=ServiceName.API))
    ensure_jwt_configured()
    app = FastAPI(
        title=settings.app_name,
        description="数字人 Agent 交互服务（MVP）：会话管理 + 文字/语音交互（SSE）",
        version="0.1.0",
        lifespan=lifespan,
    )
    # 事件仓库挂在 state 上（路由依赖读它；测试直接覆盖该属性即可换库）。
    app.state.event_repository = app_state_event_repository
    app.state.event_sink = app_state_event_sink
    app.state.metrics = app_state_metrics
    # 幂等服务（关闭时是 no-op 实现，路由不需要判空）。
    app.state.idempotency = app_state_idempotency
    # SSE 轮次注册表（路由依赖读它；测试直接覆盖该属性即可换隔离实例）。
    app.state.sse_turns = app_state_sse_turns
    # 中间件决策：CORS 必须、TrustedHost 推荐；
    # GZip 不用（SSE 流式不该压缩，会缓冲破坏实时性）。
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])  # dev；部署收紧
    app.add_middleware(RateLimitMiddleware, config=RateLimitConfig.from_settings(settings))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        # `Idempotency-Key` 必须放行：它是非简单头，浏览器会先发预检，不在白名单
        # 里就被拦在 CORS 层，请求根本到不了幂等判定（见 08 附录 §5.4）。
        allow_headers=[
            *_REQUEST_ID_HEADERS,
            "Authorization",
            "Content-Type",
            "Idempotency-Key",
            # 重连端点读它：fetch 发非简单头会先预检，不在白名单里就根本到不了路由
            # （原生 EventSource 走查询参数兜底，不需要这一项）。
            "Last-Event-ID",
        ],
        # 不回 expose_headers，浏览器侧 JS 读不到 X-Request-Id → 前端报错时无法提供 trace_id。
        # 只暴露真实会发送的头：Retry-After 由限流中间件在 429/503 上写。
        expose_headers=[REQUEST_ID_HEADER_OUT, "Retry-After"],
    )
    # 关联上下文（最外层：异常路径与第三方库日志也要带 trace_id）。
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(sessions.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")
    app.include_router(logs.router, prefix="/api/v1")
    # 指标走根路径（运维/答辩视图，与 /healthz 同族；见 app/routes/metrics.py）。
    app.include_router(metrics.router)
    # A2A 端点挂根路径（/.well-known/agent.json 与 /a2a，协议约定的绝对路径）。
    app.include_router(a2a.router)
    if runtime is not None:
        # 测试注入：ASGITransport 不触发 lifespan，直接预置 app.state.runtime。
        app.state.runtime = runtime
    return app


app = create_app()
