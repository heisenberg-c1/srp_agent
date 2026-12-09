"""进程级 SQLAlchemy 引擎注册表：运行期连接的唯一装配入口。

**边界**：这里管的是 SQLAlchemy 引擎。langgraph 的 `AsyncPostgresSaver` /
`AsyncPostgresStore` 与 Alembic 都**自建连接**、不经过本模块 —— 它们与本模块唯一的
公共通道是 `normalize_dsn()` 产出的 DSN（见下）。所以「统一」发生在 **DSN 层**，
不是引擎层：只在引擎上做文章，那三处永远吃不到配置。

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

**超时护栏**：`normalize_dsn()` 给 Postgres DSN 注入五个等待点的闸 ——
`connect_timeout`（建连，libpq 参数）与 `statement_timeout` / `lock_timeout` /
`idle_in_transaction_session_timeout`（服务端 GUC，走 `options`）；
`pool_timeout` 则是引擎构造参数（只有 QueuePool 认，NullPool 传了会 TypeError）。
WHY 前四个走 DSN：它们必须对 langgraph 与 Alembic 同样生效，而那两个消费者只接受
连接串。WHY `lock_timeout` 小于 `statement_timeout`：让锁竞争以自己的名义失败，
否则只能看到一句「语句超时」，分不清是慢查询还是等锁。

**所有权规则**（三个仓库的 `_owns_engine` 据此实现）：
注入的引擎归调用方所有，仓库只借用、不得 `dispose()`；`new_engine()` 建的归仓库所有。
共享引擎的寿命由装配层在进程退出时 `dispose_all()` 统一收口 —— 池只有一个主人。

WHY 不缓存 `:memory:`：内存库与连接一一对应，进程内共享一个 `:memory:` 引擎等于让
「两个测试各建一个仓库」共享同一份数据 —— 测试互相污染比连接数超限难查得多。故
`:memory:` 每次返回**新**引擎，保持现有测试隔离语义。
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool, StaticPool

logger = logging.getLogger(__name__)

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

# —— Postgres 超时护栏 ——
# 前三个是服务端 GUC（走 libpq options），后两个是连接层参数（走独立 query key）。
STATEMENT_TIMEOUT_MS = 5000  # 单条 SQL：超过 5s 基本是缺索引
LOCK_TIMEOUT_MS = 3000  # 等行锁：必须 < statement，才能报出「锁」而不是「语句超时」
IDLE_IN_TX_TIMEOUT_MS = 15_000  # 事务开着不干活：防漏 commit 持锁
CONNECT_TIMEOUT_S = 5  # 建连：libpq 参数，不能放进 options
POOL_TIMEOUT_S = 5.0  # 池满时最多等 5s，而不是默认 30s


def _pg_options() -> str:
    """拼服务端 GUC：随每条连接生效的会话级护栏。"""
    return (
        f"-c statement_timeout={STATEMENT_TIMEOUT_MS} "
        f"-c lock_timeout={LOCK_TIMEOUT_MS} "
        f"-c idle_in_transaction_session_timeout={IDLE_IN_TX_TIMEOUT_MS}"
    )


def _apply_pg_guards(url: str) -> str:
    """给 Postgres DSN 追加超时护栏。

    WHY 走 DSN 而不是 connect_args：这条链路上有三个消费者 —— SQLAlchemy 引擎、
    langgraph 的 AsyncPostgresSaver（from_conn_string 不暴露任何连接参数）、
    AsyncPostgresStore。只有 DSN 是三者共用的入口，一处生效即全部生效
    （实测 SQLAlchemy 会把 query 里的 connect_timeout / options 原样透传给 psycopg）。

    WHY 用 quote 而不是 urlencode：urlencode 把空格编成 `+`，libpq 不把 `+` 当空格，
    会得到 `-c+statement_timeout=5000` 并在建连期报无效参数。空格必须是 %20。
    """
    if not url.startswith("postgresql+psycopg://"):
        return url
    base, sep, query = url.partition("?")

    extra: list[str] = []
    if "connect_timeout=" not in query:
        extra.append(f"connect_timeout={CONNECT_TIMEOUT_S}")
    if "options=" not in query:
        extra.append("options=" + quote(_pg_options(), safe=""))
    else:
        # 调用方自己配了 options：尊重它，不叠加（叠加会让语义难以推断）。
        logger.warning("DSN 已自带 options，跳过会话级超时注入")

    if not extra:
        return url
    return f"{base}?{'&'.join(extra)}" + (f"&{query}" if sep and query else "")


def normalize_dsn(raw: Any) -> str | None:
    """把配置里的 DSN 归一成 SQLAlchemy 可用串，并注入 Postgres 超时护栏。

    接受 `str` / `SecretStr` / None —— 调用方不必各自 `get_secret_value()`
    （那样每个调用点都可能漏解包，而 `str(SecretStr)` 会得到 `**********`）。

    `postgres://` 与 `postgresql://` 统一转 `postgresql+psycopg://`：项目只用 psycopg 3
    异步驱动。裸 `postgres://` 在 SQLAlchemy 2.0 里**没有注册**（报
    `Can't load plugin: sqlalchemy.dialects:postgres`），而 `postgresql://` 会解析到
    默认驱动 psycopg2（项目没装）—— 两种托管服务常见前缀都必须归一。

    归一之后**一定**继续走 `_apply_pg_guards`（见函数内注释：提前 return 会让
    最常见的 `postgresql://` 写法绕过全部超时）。SQLite DSN 原样返回。
    """
    if raw is None:
        return None
    value = raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw)
    value = value.strip()
    if not value:
        return None
    if value.startswith("postgres://"):
        value = "postgresql+psycopg://" + value[len("postgres://") :]
    elif value.startswith("postgresql://"):
        value = "postgresql+psycopg://" + value[len("postgresql://") :]
    return _apply_pg_guards(value)


def libpq_dsn(raw: Any) -> str | None:
    """把配置 DSN 转成 **libpq 可直接吃**的连接串（给 psycopg / langgraph 用）。

    WHY 必须有这一步：`normalize_dsn()` 产出的是 **SQLAlchemy URL** —— `+psycopg` 是
    SQLAlchemy 的方言标记，libpq 不认识。psycopg 拿到这种串时，因为不匹配
    `postgresql://` 前缀，会退化成「关键字式 conninfo」解析：把整段
    `postgresql+psycopg://...?connect_timeout` 当成一个参数名，报
    `invalid connection option` —— 即 `AsyncPostgresStore` / `AsyncPostgresSaver`
    建连失败的根因（它们的 `from_conn_string` 直接把串交给 `psycopg.connect`）。

    WHY 只摘方言、不重拼 query：libpq 的 URI 形态**本身支持** `connect_timeout` 与
    `options` 查询参数（实测 `conninfo_to_dict` 能完整还原 GUC），所以超时护栏原样
    保留。重拼 query 会造出「两套护栏逻辑」，正是本模块开头反对的分叉。

    非 Postgres DSN（如 SQLite）原样返回：本函数对任意输入都不炸。
    """
    url = normalize_dsn(raw)
    if url is None:
        return None
    if url.startswith("postgresql+psycopg://"):
        return "postgresql://" + url[len("postgresql+psycopg://") :]
    return url


def new_engine(raw: Any = None) -> AsyncEngine:
    """构造一个**私有**引擎：不注册、不共享，由调用方（仓库）负责 `dispose()`。

    `raw` 为空 → `:memory:`：必须 StaticPool。内存库与连接一一对应，换连接即换库、
    数据凭空消失。WHY 显式写 `poolclass=StaticPool` 而依赖方言默认：aiosqlite 对非文件库
    确实会自动选 StaticPool，这里写明只是让「为什么必须是它」在代码里可见。
    `check_same_thread=False` 对 aiosqlite 同样冗余（连接在它自己的线程里创建与使用），
    保留是为了与 pysqlite 的写法一致、避免读者误以为漏配。

    真实 DSN → 普通 QueuePool，**与共享池同一套上限**（含 `pool_timeout`）：私有引擎
    也是池，不设上限同样会按 SQLAlchemy 默认的 5+10 放大连接数、按 30s 排队。
    """
    url = normalize_dsn(raw)
    if url is None:
        return create_async_engine(
            MEMORY_DSN, poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
    return create_async_engine(
        url,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_timeout=POOL_TIMEOUT_S,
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
    url = normalize_dsn(raw)
    if url is None:
        return new_engine(None)
    if (engine := _pooled.get(url)) is not None:
        return engine

    engine = create_async_engine(
        url,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_timeout=POOL_TIMEOUT_S,
        pool_pre_ping=True,
        pool_recycle=POOL_RECYCLE_S,
    )
    _pooled[url] = engine
    return engine


def get_no_pool_engine(raw: Any = None) -> AsyncEngine:
    """取该 DSN 的 **NullPool** 引擎（跨事件循环写入用，不占池预算）。

    `:memory:` 例外仍走 StaticPool —— 内存库换连接即换库，NullPool 会让数据凭空消失。

    WHY 不传 `pool_timeout`：`NullPool.__init__` 没有该形参，传了直接 TypeError。
    它没有"等池"这一步（每次新建连接），语句级超时照样生效（在 DSN 里）。
    """
    url = normalize_dsn(raw)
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
