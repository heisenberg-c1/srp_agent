"""指标路由：`GET /metrics`（进程内轻量指标）+ `GET /metrics/prometheus`。

WHY 不在 `/api/v1` 下：这是**运维/答辩视图**，不是产品接口 —— 放根路径与 `/healthz`
同一族，将来若接抓取端也不必改路径。

WHY 不做鉴权：内容只有计数与分布（无消息原文、无用户标识、无密钥）—— 与事件表不同，
它不是「按用户隔离的数据」，而是进程自述。若暴露在公网，按 TrustedHost / 网关侧收紧。

WHY 两个端点并存而非替换：JSON 版是**人读**的，文本版是**机读**的
。同一份内存状态两种序列化，不构成第二套口径。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response

from app.deps import get_metrics
from app.metrics import MetricsRegistry
from app.metrics_prom import CONTENT_TYPE, render_prometheus
from app.models import MetricsResponse
from settings import get_settings

router = APIRouter(tags=["metrics"])

MetricsDep = Annotated[MetricsRegistry, Depends(get_metrics)]


@router.get("/metrics", response_model=MetricsResponse)
async def metrics(registry: MetricsDep) -> MetricsResponse:
    """当前进程的指标快照（读内存计数，不查库、不阻塞）。"""
    return MetricsResponse(**registry.snapshot())


@router.get("/metrics/prometheus", include_in_schema=False)
async def metrics_prometheus(request: Request) -> Response:
    """Prometheus 文本格式（抓取端入口）。

    `include_in_schema=False`：运维接口不该出现在对外 API 文档里。

    两个额外指标从 `app.state` 取而非 registry：`dropped` 属于事件 sink、
    SSE 活跃轮次属于 TurnRegistry —— 它们不是「事件折叠」的产物，
    塞进 MetricsRegistry 会让折叠器承担它不该承担的职责。
    """
    state = request.app.state
    # `sse_turns` 只在 lifespan 里装配（测试用 ASGITransport 不跑 lifespan），
    # 故两级 getattr 兜底：缺对象 → 空表 → 0，而不是让运维接口 500。
    turns = getattr(getattr(state, "sse_turns", None), "_turns", {})
    # 同理 `runtime`：未跑 lifespan 时不存在 → 0（= 尚未装配，不是"降级"）。
    runtime = getattr(state, "runtime", None)
    body = render_prometheus(
        state.metrics,
        environment=get_settings().environment,
        sink_dropped=getattr(state.event_sink, "dropped", 0),
        # 注意：读的是私有属性。TurnRegistry 加只读 property 后应改用它
        # （抓取路径不该依赖内部结构，否则将来重构会静默改坏这一行）。
        sse_active=len(turns),
        # 装配期事实：MCP 重试耗尽会降级为空工具集，这是它唯一的直接信号。
        tools_registered=getattr(runtime, "tools_count", 0),
    )
    return Response(body, media_type=CONTENT_TYPE)
