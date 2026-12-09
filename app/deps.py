"""FastAPI 依赖：从 app.state 取 AgentRuntime（组合根）、事件仓库与指标注册表。

Agent 装配统一由 `agent/runtime.py`（AgentRuntime.create）在 lifespan 完成，
路由层只消费组合根暴露的会话与对话编排方法，不接触 Agent 内部实现。

`get_event_repository` 返回的是 `create_app` 装配的**进程级**事件仓库：与带外 sink
共享同一实例（同一连接池），保证「写入的事件」与「接口读到的事件」是同一份数据。
`get_metrics` 同理取进程级指标注册表（由 lifespan 订阅事件总线，见 app/main.py）。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from agent.runtime import AgentRuntime
from app.idempotency import IdempotencyService
from app.metrics import MetricsRegistry
from app.sse_turns import TurnRegistry
from shared.events_store import EventRepository


def get_runtime(request: Request) -> AgentRuntime:
    """获取应用级 AgentRuntime（lifespan 装配到 app.state.runtime）。"""
    return request.app.state.runtime


def get_event_repository(request: Request) -> EventRepository:
    """获取应用级事件仓库（`create_app` 直接装配到 app.state；读写共享同一实例）。"""
    return request.app.state.event_repository


def get_metrics(request: Request) -> MetricsRegistry:
    """获取应用级指标注册表（`create_app` 装配；lifespan 起才订阅事件总线）。"""
    return request.app.state.metrics


def get_idempotency(request: Request) -> IdempotencyService:
    """获取应用级幂等服务（`create_app` 装配；关闭时为 no-op 实现）。"""
    return request.app.state.idempotency


def get_turn_registry(request: Request) -> TurnRegistry:
    """获取应用级 SSE 轮次注册表（lifespan 装配到 `app.state.sse_turns`）。

    WHY 放 deps 而不是路由层：与 runtime / event_repository / metrics / idempotency
    同构 —— 路由只声明「我要一个注册表」，不认识 app.state 的键名。将来换 Redis 版
    或多进程实现，只改装配处，路由签名不动。
    """
    return request.app.state.sse_turns


IdempotencyDep = Annotated[IdempotencyService, Depends(get_idempotency)]
TurnRegistryDep = Annotated[TurnRegistry, Depends(get_turn_registry)]
