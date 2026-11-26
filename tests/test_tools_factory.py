"""agent/tools/factory.py 测试：超时注入 + 服务不可达时的降级。

WHY 降级必须测：MCP 服务故障不得拖垮 Agent 进程，重试耗尽要返回空工具集而非抛错。
WHY 超时注入必须测：值错了不会报错，只在运行期表现为「每次调用立即超时」
（如误写 `timedelta()`）或「永不超时」（如漏传 `session_kwargs`）。
"""

from __future__ import annotations

from datetime import timedelta

from agent.core.config import AgentFrameworkConfig, MCPToolsConfig
from agent.tools import build_tools_from_mcp
from agent.tools.factory import _with_timeout

# 端口 1 的 localhost 连接必然被拒（无服务监听），用于确定性触发 get_tools 失败。
_UNREACHABLE_URL = "http://127.0.0.1:1/mcp"


async def test_mcp_unavailable_yields_empty_tools() -> None:
    """MCP 不可达且重试耗尽（mcp_max_retries=0 → 仅 1 次尝试）→ 空工具集，不抛错。"""
    cfg = AgentFrameworkConfig(tools=MCPToolsConfig(mcp_max_retries=0, mcp_timeout_s=2))
    servers = {"broken": {"transport": "streamable_http", "url": _UNREACHABLE_URL}}

    async with build_tools_from_mcp(cfg, servers=servers) as tools:
        assert tools == []


async def test_mcp_unavailable_with_retries_yields_empty_tools() -> None:
    """带重试（mcp_max_retries=2）同样降级为空工具集（重试本身也失败）。"""
    cfg = AgentFrameworkConfig(tools=MCPToolsConfig(mcp_max_retries=2, mcp_timeout_s=2))
    servers = {"broken": {"transport": "streamable_http", "url": _UNREACHABLE_URL}}

    async with build_tools_from_mcp(cfg, servers=servers) as tools:
        assert tools == []


async def test_unknown_server_falls_back_to_default_timeout() -> None:
    """未登记在 overrides 里的 server 走兜底值，而不是 KeyError 让进程起不来。

    WHY 必须测：overrides 是手写字面量，servers 由装配层决定，两者无编译期约束；
    取不到值时 KeyError 发生在 AgentRuntime.create() 里，会直接让 lifespan 失败。
    """
    cfg = AgentFrameworkConfig(tools=MCPToolsConfig(mcp_max_retries=0, mcp_timeout_s=2))
    servers = {"brand_new_mcp": {"transport": "streamable_http", "url": _UNREACHABLE_URL}}

    async with build_tools_from_mcp(cfg, servers=servers) as tools:
        assert tools == []


def test_all_transports_get_rpc_timeout() -> None:
    """stdio 只能靠 session_kwargs；HTTP 另加传输层两道闸。"""
    source = {"transport": "stdio", "command": "python", "args": ["-m", "x"]}
    stdio = _with_timeout(source, timeout_s=10.0)
    assert stdio["session_kwargs"]["read_timeout_seconds"] == timedelta(seconds=10)
    assert "timeout" not in stdio  # stdio 不该凭空多出 HTTP 字段
    assert "session_kwargs" not in source  # 不改动入参

    http = _with_timeout({"transport": "streamable_http", "url": "http://x/mcp"}, timeout_s=10.0)
    assert http["timeout"] == 10.0
    assert http["sse_read_timeout"] == 20.0  # 必须比 RPC 级宽松，让后者先触发
    assert http["session_kwargs"]["read_timeout_seconds"] == timedelta(seconds=10)
