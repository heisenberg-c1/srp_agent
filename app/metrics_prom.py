"""Prometheus 文本暴露层：把 MetricsRegistry 的当前状态渲染成 exposition 文本。

WHY 独立文件而非塞进 `app/metrics.py`：`metrics.py` 是**事件折叠器**（写入侧），
本模块是**序列化器**（只读侧）。两者混在一起会让「指标怎么算」和「指标怎么输出」
纠缠——将来换输出格式不该碰折叠逻辑。

WHY 手写而不引 prometheus_client：exposition 是纯文本协议，渲染是纯函数，
几十行即可；引库的代价是全局 `REGISTRY` 与 pytest 多 app 场景的重复注册冲突
（本项目 `create_app()` 会被反复调用）。零依赖 = 零副作用。

WHY 只读不缓存：抓取间隔 15s、单 target，渲染耗时微秒级；
缓存反而引入「快照过期」这一类新 bug。

口径：**只暴露 Langfuse 结构上答不了的指标** —— 入口状态码分布（含未入图的
4xx）、事件队列丢弃、SSE 活跃轮次、工具调用状态。意图分布 / token 成本 / 逐轮延迟归因
留在 Langfuse，不在此重复（否则就是两套口径打架）。

已知取舍：`DurationWindow` 存的是 count/sum/百分位、不是分桶，故只能输出
`summary` 而非 `histogram`。单实例下 summary 足够；**上多副本必须换 histogram**（summary
的 quantile 数学上不可跨实例聚合）。
"""

from __future__ import annotations

import os
from typing import Final

from app.metrics import MetricsRegistry

# 规范 Content-Type（Prometheus 按此判断格式版本；缺 version 会退化到 legacy 解析）
CONTENT_TYPE: Final = "text/plain; version=0.0.4; charset=utf-8"

# 文本格式转义：反斜杠、换行、双引号。顺序由 maketrans 一次性完成，不会重复转义。
_ESCAPE = str.maketrans({"\\": "\\\\", "\n": "\\n", '"': '\\"'})


def _q(value: object) -> str:
    """把一个 label 值渲染成 `"..."`（含转义）。"""
    return '"' + str(value).translate(_ESCAPE) + '"'


def _num(value: float | int) -> str:
    """数值渲染：整数原样，浮点保留 6 位有效数字（避免 1e-07 这类难读形态）。"""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6g}"


class _Doc:
    """按 Prometheus 文本协议顺序拼装：每个 family 先 HELP/TYPE，再样本。"""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._declared: set[str] = set()

    def family(self, name: str, mtype: str, help_text: str) -> None:
        """声明一个 metric family（幂等：重复调用只生效一次）。"""
        if name in self._declared:
            return
        self._declared.add(name)
        self._lines.append(f"# HELP {name} {help_text.translate(_ESCAPE)}")
        self._lines.append(f"# TYPE {name} {mtype}")

    def sample(self, name: str, labels: list[tuple[str, object]], value: object) -> None:
        """输出一条样本。"""
        if labels:
            body = ",".join(f"{key}={_q(val)}" for key, val in labels)
            self._lines.append(f"{name}{{{body}}} {_num(value)}")
        else:
            self._lines.append(f"{name} {_num(value)}")

    def summary(
        self,
        name: str,
        help_text: str,
        *,
        count: int,
        total_ms: int,
        p50_ms: float,
        p95_ms: float,
        labels: list[tuple[str, object]],
    ) -> None:
        """输出一个 summary（quantile + _count + _sum）。

        WHY 时间统一转秒：Prometheus 生态约定 `_seconds` 后缀，Grafana 面板
        与告警模板都按秒写；混用毫秒会让每个查询都要记得除以 1000。
        """
        self.family(name, "summary", help_text)
        for quantile, value_ms in (("0.5", p50_ms), ("0.95", p95_ms)):
            self.sample(name, [*labels, ("quantile", quantile)], value_ms / 1000)
        self.sample(f"{name}_count", labels, count)
        self.sample(f"{name}_sum", labels, total_ms / 1000)

    def render(self) -> str:
        """最终文本（结尾换行是协议要求）。"""
        return "\n".join(self._lines) + "\n"


def render_prometheus(
    registry: MetricsRegistry,
    *,
    environment: str = "",
    sink_dropped: int = 0,
    sse_active: int = 0,
    tools_registered: int = 0,
) -> str:
    """把指标注册表的当前状态渲染成 Prometheus 文本。

    `sink_dropped` / `sse_active` / `tools_registered` 由调用方从 `app.state` 取：
    它们不在 `MetricsRegistry` 里（分别属于事件 sink、SSE 注册表、runtime 装配事实），
    强行塞进 registry 会让折叠器承担它不该承担的职责。

    `tools_registered` 是本层唯一"装配期事实"型指标：它让「空工具集」变成可直接观测的
    状态，而不是靠「有对话但零工具调用」去猜（闲聊本来就不调工具，那个推断必然误报）。
    """
    doc = _Doc()

    # —— 身份与存活 ——
    doc.family("srp_info", "gauge", "Service build info; always 1.")
    doc.sample(
        "srp_info",
        [
            ("service", registry.service or "unknown"),
            ("environment", environment or "unknown"),
            ("pid", os.getpid()),
        ],
        1,
    )
    doc.family("srp_uptime_seconds", "gauge", "Process uptime in seconds.")
    doc.sample("srp_uptime_seconds", [], registry.uptime_s)

    # —— 入口流量 ——
    doc.family("srp_requests_total", "counter", "Requests received, by source.")
    for source, count in registry.requests_by_source.items():
        doc.sample("srp_requests_total", [("source", source or "unknown")], count)

    doc.family(
        "srp_responses_by_status_total",
        "counter",
        "Responses by terminal status (includes pre-graph 4xx).",
    )
    for status, count in registry.responses_by_status.items():
        doc.sample("srp_responses_by_status_total", [("status", status or "unknown")], count)

    doc.family("srp_interactions_total", "counter", "Completed agent turns.")
    doc.sample("srp_interactions_total", [], registry.responses_by_source.get("agent", 0))

    total_responses = sum(registry.responses_by_status.values())
    doc.family("srp_error_ratio", "gauge", "Errors / responses over process lifetime.")
    doc.sample(
        "srp_error_ratio",
        [],
        round(registry.errors / total_responses, 4) if total_responses else 0.0,
    )

    # —— 延迟（summary：单实例够用，多副本需换 histogram，见模块 docstring）——
    for source, window in registry.latency_by_source.items():
        if not window.count:
            continue
        doc.summary(
            "srp_request_duration_seconds",
            "Request duration by source.",
            count=window.count,
            total_ms=window.total_ms,
            p50_ms=window.percentile(50),
            p95_ms=window.percentile(95),
            labels=[("source", source or "unknown")],
        )

    # —— 工具 ——
    doc.family("srp_tool_status_total", "counter", "Tool calls by terminal status.")
    for status, count in registry.tools_by_status.items():
        doc.sample("srp_tool_status_total", [("status", status or "unknown")], count)

    doc.family("srp_tool_calls_total", "counter", "Tool calls by tool name.")
    for name, count in registry.tools_by_name.items():
        doc.sample("srp_tool_calls_total", [("tool", name or "unknown")], count)

    tools_total = sum(registry.tools_by_status.values())
    doc.family("srp_tool_success_ratio", "gauge", "Successful tool calls / total.")
    doc.sample(
        "srp_tool_success_ratio",
        [],
        round(registry.tools_by_status.get("ok", 0) / tools_total, 4) if tools_total else 0.0,
    )

    if registry.tool_latency.count:
        doc.summary(
            "srp_tool_duration_seconds",
            "Tool call duration.",
            count=registry.tool_latency.count,
            total_ms=registry.tool_latency.total_ms,
            p50_ms=registry.tool_latency.percentile(50),
            p95_ms=registry.tool_latency.percentile(95),
            labels=[],
        )

    # —— 工具装配（**能力**，不是表现）——
    # 与上面的 tool_* 区分：那些是"实际调用发生了什么"，这个是"启动时手里有几个工具"。
    # 空工具集只能从这里看出来 —— 从调用结果反推必然与"这轮不需要工具"混淆。
    doc.family(
        "srp_tools_registered",
        "gauge",
        "Tools loaded from MCP at startup; 0 means degraded to an empty toolset.",
    )
    doc.sample("srp_tools_registered", [], tools_registered)

    # —— 资源与静默失败 ——
    doc.family(
        "srp_event_sink_dropped_total",
        "counter",
        "Events dropped by the store sink (queue full).",
    )
    doc.sample("srp_event_sink_dropped_total", [], sink_dropped)

    doc.family("srp_sse_turns_active", "gauge", "Active SSE turns held in memory.")
    doc.sample("srp_sse_turns_active", [], sse_active)

    # —— 用量（P1，Langfuse 也有；保留是因为它零成本，且能交叉校验）——
    doc.family("srp_tokens_total", "counter", "LLM tokens consumed, by kind.")
    for kind, value in registry.tokens.items():
        doc.sample("srp_tokens_total", [("kind", kind)], value)

    return doc.render()


__all__ = ["CONTENT_TYPE", "render_prometheus"]
