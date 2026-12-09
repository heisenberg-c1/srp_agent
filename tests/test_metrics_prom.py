"""Prometheus 文本暴露层单测（离线）：渲染口径 + 转义 + 路由。

口径（附录 A §4）：暴露层是**纯只读序列化器** —— 不产生任何新打点，只把
`MetricsRegistry` 的内存状态翻译成 exposition 文本。因此用例都是「喂事件 → 断言文本」，
与 `test_metrics.py` 同源同风格。

三条硬约束（协议要求，破了抓取端会静默丢样本）：
- 每条样本行必须是 `<name>{labels} <value>`，数值不得带引号；
- label 值必须转义 `\\` / `\\n` / `"`（否则一个带引号的状态码就能破坏整页解析）；
- 每个 family 先 `# HELP` / `# TYPE`，再样本。
"""

from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from app.main import create_app
from app.metrics import SOURCE_AGENT, SOURCE_HTTP, MetricsRegistry
from app.metrics_prom import CONTENT_TYPE, render_prometheus
from shared.logging import (
    EVENT_REQUEST_FINISHED,
    EVENT_REQUEST_RECEIVED,
    EVENT_TOOL_CALLED,
    LogEvent,
)


def _received(*, source: str = SOURCE_AGENT) -> LogEvent:
    return LogEvent(event=EVENT_REQUEST_RECEIVED, status="received", fields={"source": source})


def _finished(
    *,
    source: str = SOURCE_AGENT,
    status: str = "completed",
    code: str | None = None,
    duration_ms: int | None = 100,
) -> LogEvent:
    return LogEvent(
        event=EVENT_REQUEST_FINISHED,
        status=status,
        code=code,
        duration_ms=duration_ms,
        fields={"source": source},
    )


def _tool(name: str = "clock", *, status: str = "ok", duration_ms: int | None = 20) -> LogEvent:
    return LogEvent(
        event=EVENT_TOOL_CALLED,
        status=status,
        tool_name=name,
        duration_ms=duration_ms,
        fields={},
    )


def _lines(body: str) -> list[str]:
    """去掉注释行，只留样本行（断言数值时不被 HELP/TYPE 干扰）。"""
    return [line for line in body.splitlines() if line and not line.startswith("#")]


# —— 协议形态 ——


def test_render_starts_with_help_and_declares_every_family() -> None:
    """输出以 `# HELP` 开头，且每条样本的 family 都有 TYPE 声明。"""
    body = render_prometheus(MetricsRegistry(service="api"), environment="dev")
    assert body.startswith("# HELP ")
    assert body.endswith("\n")  # 结尾换行是协议要求

    declared = {line.split()[2] for line in body.splitlines() if line.startswith("# TYPE ")}
    for line in _lines(body):
        name = line.split("{")[0].split(" ")[0]
        # summary 的 _count/_sum 共用基名声明，不算缺失
        base = name.removesuffix("_count").removesuffix("_sum")
        assert base in declared or name in declared, f"{name} 缺少 TYPE 声明"


def test_empty_registry_is_still_valid() -> None:
    """全新进程：无延迟样本、无工具调用，但页面依然可解析（不能输出半个 family）。"""
    body = render_prometheus(MetricsRegistry(service="api"))
    assert "srp_request_duration_seconds" not in body  # 零样本 → 整个 summary 不出现
    assert "srp_tool_duration_seconds" not in body
    assert "srp_error_ratio 0" in body
    assert "srp_event_sink_dropped_total 0" in body


# —— 数值口径 ——


def test_render_folds_lifecycle() -> None:
    """请求 / 状态码 / 错误率 / 交互数各自落到对应 family。"""
    registry = MetricsRegistry(service="api")
    registry.observe(_received())
    registry.observe(_received(source=SOURCE_HTTP))
    registry.observe(_finished(status="completed", duration_ms=200))
    registry.observe(_finished(status="error", code="llm_error.timeout", duration_ms=400))

    body = render_prometheus(registry, environment="dev")
    lines = _lines(body)

    assert 'srp_requests_total{source="agent"} 1' in lines
    assert 'srp_requests_total{source="http"} 1' in lines
    assert 'srp_responses_by_status_total{status="completed"} 1' in lines
    assert 'srp_responses_by_status_total{status="error"} 1' in lines
    assert "srp_interactions_total 2" in lines
    assert "srp_error_ratio 0.5" in lines


def test_summary_uses_seconds_and_exact_totals() -> None:
    """延迟统一转秒，`_count` / `_sum` 用 `total_ms` 精确累计（不靠取整的 avg 反推）。"""
    registry = MetricsRegistry(service="api")
    registry.observe(_finished(duration_ms=850))
    registry.observe(_finished(duration_ms=4100))

    body = render_prometheus(registry)
    lines = _lines(body)

    assert 'srp_request_duration_seconds{source="agent",quantile="0.5"} 0.85' in lines
    assert 'srp_request_duration_seconds{source="agent",quantile="0.95"} 4.1' in lines
    assert 'srp_request_duration_seconds_count{source="agent"} 2' in lines
    assert 'srp_request_duration_seconds_sum{source="agent"} 4.95' in lines


def test_agent_and_http_latency_stay_separated() -> None:
    """两个 source 分列（混在一起会把 SSE 下发算进 Agent 延迟）。"""
    registry = MetricsRegistry(service="api")
    registry.observe(_finished(source=SOURCE_AGENT, duration_ms=200))
    registry.observe(_finished(source=SOURCE_HTTP, duration_ms=900))

    body = render_prometheus(registry)
    assert 'srp_request_duration_seconds_sum{source="agent"} 0.2' in _lines(body)
    assert 'srp_request_duration_seconds_sum{source="http"} 0.9' in _lines(body)


def test_tool_metrics() -> None:
    """工具按名字与状态分别成序列，成功率单列。"""
    registry = MetricsRegistry(service="api")
    registry.observe(_tool("clock", duration_ms=10))
    registry.observe(_tool("clock", duration_ms=30))
    registry.observe(_tool("search_knowledge", status="error", duration_ms=90))

    body = render_prometheus(registry)
    lines = _lines(body)

    assert 'srp_tool_calls_total{tool="clock"} 2' in lines
    assert 'srp_tool_calls_total{tool="search_knowledge"} 1' in lines
    assert 'srp_tool_status_total{status="ok"} 2' in lines
    assert 'srp_tool_status_total{status="error"} 1' in lines
    assert "srp_tool_success_ratio 0.6667" in lines


def test_extra_metrics_are_passed_through() -> None:
    """sink 丢弃数与 SSE 活跃轮次由调用方透传（不在 registry 里）。"""
    body = render_prometheus(MetricsRegistry(service="api"), sink_dropped=7, sse_active=3)
    lines = _lines(body)
    assert "srp_event_sink_dropped_total 7" in lines
    assert "srp_sse_turns_active 3" in lines


def test_tools_registered_is_always_emitted() -> None:
    """装配期工具数单独成一条 gauge：0 必须出现（"没有工具"本身就是信号）。

    WHY 单独一条：空工具集无法从 tool_called 反推 —— 闲聊本来就不调工具。
    缺席的样本在 Prometheus 里等于"不知道"，所以默认 0 也必须渲染出来。
    """
    assert "srp_tools_registered 7" in _lines(
        render_prometheus(MetricsRegistry(), tools_registered=7)
    )
    assert "srp_tools_registered 0" in _lines(render_prometheus(MetricsRegistry()))


# —— 转义（破了会静默毁掉整页解析）——


def test_label_values_are_escaped() -> None:
    """label 值里的引号 / 反斜杠 / 换行必须转义，否则整页样本解析失败。"""
    registry = MetricsRegistry(service="api")
    registry.observe(_finished(status='we"ird\\status\nnext'))

    body = render_prometheus(registry)
    line = next(ln for ln in _lines(body) if ln.startswith("srp_responses_by_status_total{"))
    assert '\\"' in line  # 引号被转义
    assert "\\\\" in line  # 反斜杠被转义
    assert "\\n" in line  # 换行变成字面 \n（不会真的换行）
    assert len(line.splitlines()) == 1


def test_help_text_is_single_line() -> None:
    """HELP 文本不得含裸换行（协议里换行即行结束）。"""
    body = render_prometheus(MetricsRegistry(service="api"))
    for line in body.splitlines():
        if line.startswith("# HELP "):
            assert "\n" not in line


# —— 路由 ——


async def test_route_serves_prometheus_text() -> None:
    """`GET /metrics/prometheus` 下发文本格式，Content-Type 带 version。"""
    app = create_app()
    app.state.metrics.observe(_received())
    app.state.metrics.observe(_finished(duration_ms=42))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/metrics/prometheus")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith(CONTENT_TYPE)
    assert resp.text.startswith("# HELP ")
    assert 'srp_request_duration_seconds_sum{source="agent"} 0.042' in resp.text


async def test_route_works_without_lifespan() -> None:
    """未跑 lifespan（无 sse_turns）时不得 500 —— 运维接口的可用性不该依赖装配顺序。"""
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/metrics/prometheus")

    assert resp.status_code == 200
    assert "srp_sse_turns_active 0" in resp.text


async def test_route_is_hidden_from_openapi() -> None:
    """运维接口不进对外 API 文档（与 `/healthz` 同族的约定）。"""
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        schema = (await client.get("/openapi.json")).json()

    assert "/metrics" in schema["paths"]
    assert "/metrics/prometheus" not in schema["paths"]
