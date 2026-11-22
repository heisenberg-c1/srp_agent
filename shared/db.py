"""进程级引擎注册表：全项目**唯一**的异步引擎/连接池来源。

WHY 统一入口：DSN 归一（`postgres://` → `postgresql+psycopg://`）、池参数、生命周期
原本在 `agent/session/repository.py`、`shared/events_store.py`、`shared/lark/repository.py`
各写一份，已经漂移成两套互不相同的池策略（NullPool / 默认 QueuePool），且没有一处
显式配置上限。新增第四个仓库时只会继续复制粘贴。这里收敛为两个共享入口 + 一个私有入口：

- `get_engine()`：**共享 QueuePool**，给「同一事件循环内、短事务、高频」的表用
  （`sessions` / `lark_bindings`）。同一 DSN 全进程一个引擎 —— 池上限不再随仓库
  数量线性放大，`pool_pre_ping` / `pool_recycle` 也只在一处配置。
- `get_no_pool_engine()`：**NullPool**，给「跨事件循环写」的路径用
  （`interaction_events` 的带外 sink 线程有自己的常驻循环；连接池会把连接绑在
  「建它的那个循环」上，跨循环复用直接报错）。NullPool 每次操作新建、用完即关，
  天然跨循环安全，且**不占用池预算**。
- `new_engine()`：**私有**引擎（不注册、不共享），仓库在未注入 engine 时自建，
  由仓库自己的 `aclose()` 释放。dev 的 `:memory:` 与测试隔离走这条路。

**所有权规则**（三个仓库的 `_owns_engine` 据此实现）：
注入的引擎归调用方所有，仓库只借用、不得 `dispose()`；`new_engine()` 建的归仓库所有。
共享引擎的寿命由装配层在进程退出时 `dispose_all()` 统一收口 —— 池只有一个主人。

WHY 不缓存 `:memory:`：内存库与连接一一对应，进程内共享一个 `:memory:` 引擎等于让
「两个测试各建一个仓库」共享同一份数据 —— 测试互相污染比连接数超限难查得多。故
`:memory:` 每次返回**新**引擎，保持现有测试隔离语义。
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool, StaticPool

# dev 默认库：`:memory:` 与连接一一对应，必须单连接锁死（见 `new_engine`）。
MEMORY_DSN = "sqlite+aiosqlite:///:memory:"

# 单池上限：`pool_size`（常驻）+ `max_overflow`（峰值临时）。
# 预算算法（Postgres 默认 max_connections=100）：
#   单进程 = 5 + 5 = 10；4 worker = 40
#   加 langgraph 的 2 条常驻单连接 × 4 = 8 → 48
#   再给 lark_mcp 进程与运维客户端留余量 → 安全。
# 会话表是「单行点查 + 短事务」，个位数连接足够撑起数百 RPS；调大前先算这笔账。
POOL_SIZE = 5
MAX_OVERFLOW = 5
# 30 分钟回收：防 NAT/负载均衡静默断连后取到「假活」连接（与 pre_ping 双保险）。
POOL_RECYCLE_S = 1800

# 两个注册表分开存：同一 DSN 可能同时需要「池化」与「无池」两种引擎
# （如 api 进程里 sessions 走池、interaction_events 走 NullPool）。
_pooled: dict[str, AsyncEngine] = {}
_unpooled: dict[str, AsyncEngine] = {}


def _normalize_dsn(raw: Any) -> str | None:
    """把配置里的 DSN 归一成 SQLAlchemy 可用串；空值归一为 None（= 用内存库）。

    接受 `str` / `SecretStr` / None —— 调用方不必各自 `get_secret_value()`
    （那样每个调用点都可能漏解包，而 `str(SecretStr)` 会得到 `**********`）。

    `postgres://` 与 `postgresql://` 统一转 `postgresql+psycopg://`：项目只用 psycopg 3
    异步驱动。裸 `postgres://` 在 SQLAlchemy 2.0 里**没有注册**（报
    `Can't load plugin: sqlalchemy.dialects:postgres`），而 `postgresql://` 会解析到
    默认驱动 psycopg2（项目没装）—— 两种托管服务常见前缀都必须归一。
    """
    if raw is None:
        return None
    value = raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw)
    value = value.strip()
    if not value:
        return None
    if value.startswith("postgres://"):
        return "postgresql+psycopg://" + value[len("postgres://") :]
    if value.startswith("postgresql://"):
        return "postgresql+psycopg://" + value[len("postgresql://") :]
    return value


def new_engine(raw: Any = None) -> AsyncEngine:
    """构造一个**私有**引擎：不注册、不共享，由调用方（仓库）负责 `dispose()`。

    `raw` 为空 → `:memory:`：必须 StaticPool。内存库与连接一一对应，换连接即换库、
    数据凭空消失。WHY 显式写 `poolclass=StaticPool` 而依赖方言默认：aiosqlite 对非文件库
    确实会自动选 StaticPool，这里写明只是让「为什么必须是它」在代码里可见。
    `check_same_thread=False` 对 aiosqlite 同样冗余（连接在它自己的线程里创建与使用），
    保留是为了与 pysqlite 的写法一致、避免读者误以为漏配。

    真实 DSN → 普通 QueuePool，**与共享池同一套上限**：私有引擎也是池，不设上限同样
    会按 SQLAlchemy 默认的 5+10 放大连接数。
    """
    url = _normalize_dsn(raw)
    if url is None:
        return create_async_engine(
            MEMORY_DSN, poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
    return create_async_engine(
        url,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_pre_ping=True,
        pool_recycle=POOL_RECYCLE_S,
    )


def get_engine(raw: Any = None) -> AsyncEngine:
    """取该 DSN 的**共享**池化引擎（同 DSN 全进程复用同一个实例）。

    `raw` 为空 → 退化为 `new_engine(None)`（每次一份独立内存库，保证测试隔离）。
    真实 DSN → 首次调用建引擎并登记，后续调用直接返回 —— 第二个仓库借的是同一份
    连接配额，边际成本为 0。

    返回的引擎归**进程**所有：仓库拿到它之后不得 `dispose()`，统一由 `dispose_all()`
    在应用退出时释放。
    """
    url = _normalize_dsn(raw)
    if url is None:
        return new_engine(None)
    if (engine := _pooled.get(url)) is not None:
        return engine

    engine = create_async_engine(
        url,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_pre_ping=True,
        pool_recycle=POOL_RECYCLE_S,
    )
    _pooled[url] = engine
    return engine


def get_no_pool_engine(raw: Any = None) -> AsyncEngine:
    """取该 DSN 的 **NullPool** 引擎（跨事件循环写入用，不占池预算）。

    `:memory:` 例外仍走 StaticPool —— 内存库换连接即换库，NullPool 会让数据凭空消失。
    """
    url = _normalize_dsn(raw)
    if url is None:
        return new_engine(None)
    if (engine := _unpooled.get(url)) is not None:
        return engine

    engine = create_async_engine(url, poolclass=NullPool)
    _unpooled[url] = engine
    return engine


async def dispose_all() -> None:
    """释放全部注册引擎（应用 lifespan 退出时调用一次；测试收尾亦可用）。

    WHY 必须集中释放：仓库的 `aclose()` 对注入引擎是 no-op（否则第一个关闭的仓库
    会把同进程其它仓库的池一起关掉），所以「共享池的寿命」必须由装配层显式收口。
    注意它**只管共享引擎**：仓库自建的私有引擎（dev `:memory:` / 测试）仍由各自的
    `aclose()` 释放 —— 两者的职责不重叠、也不能互相替代。
    """
    for registry in (_pooled, _unpooled):
        engines = list(registry.values())
        registry.clear()
        for engine in engines:
            await engine.dispose()
