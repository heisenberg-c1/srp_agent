"""Alembic 运行环境。

职责：把「模型 metadata」与「真实 DSN」交给 Alembic。两者都由本文件提供，
`alembic.ini` 的 `sqlalchemy.url` 保持为空 —— 密钥不进版本库。

WHY 不沿用模板的 `async_engine_from_config`：它从 alembic.ini 的 `sqlalchemy.url`
读 URL，本项目该值为空 → `create_async_engine("")` 抛
`ArgumentError: Could not parse SQLAlchemy URL from given URL string`。
"""

from __future__ import annotations

import asyncio
import os
import sys
from logging.config import fileConfig

from alembic import context
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from agent.session.repository import _Base as SessionBase
from settings import get_settings
from shared.events_store import _Base as EventBase
from shared.idempotency import _Base as IdempotencyBase
from shared.lark.repository import _Base as LarkBase

# 显式指定 .env 位置（migrations/ 的上一级）：不依赖调用 alembic 时的工作目录。
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)


def _normalize(url: str) -> str:
    """同步方言名 → 异步驱动名。

    `settings.database_url` 写的是 `postgresql://...`（人读友好），SQLAlchemy 会据此
    找 **psycopg2**；本项目只装了 `psycopg[binary]`（异步驱动 psycopg3），不转换就是
    `ModuleNotFoundError: psycopg2`。转换口径与 `shared/events_store.py:_build_engine`
    一致（那里是运行期，这里是迁移期，两处必须同一规则）。
    """
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def _database_url() -> str:
    """迁移专用 DSN：必须指向真实库，拒绝内存回退。"""
    settings = get_settings()
    if settings.database_url is None:
        raise RuntimeError(
            "DATABASE_URL 未配置。Alembic 迁移必须指向真实库，不能用 SQLite memory 回退。"
        )
    url = _normalize(settings.database_url.get_secret_value())
    if ":memory:" in url:
        raise RuntimeError(
            "DATABASE_URL 指向 SQLite 内存库。迁移会「成功」但库随进程消失，请指向真实库。"
        )
    return url


def _lark_in_same_db(main_url: str) -> bool:
    """飞书绑定表是否与主库同库（决定要不要纳入 autogenerate）。

    服务侧 `services/lark_mcp/config.py:binding_database_url` 的裁决是
    「LARK_DATABASE_URL 优先，缺省回退 DATABASE_URL」，本函数镜像同一口径：
    未配置或两者同值 → 同库，四张表一起迁移；dev 的 .env 把绑定域指向
    `.lark.db` → 不同库，必须排除。

    WHY 必须排除：autogenerate 只认「一个连接 + 一份 metadata」，把不同库的表塞进来
    会生成 `create_table('lark_bindings')` 并建到 Postgres，而 lark_mcp 实际读写
    SQLite —— 迁移「成功」、功能却查不到数据，属于最难查的一类错位。
    """
    lark_url = os.environ.get("LARK_DATABASE_URL")
    if not lark_url:
        return True
    return _normalize(lark_url) == main_url


def _target_metadata(main_url: str) -> list:
    targets = [SessionBase.metadata, EventBase.metadata, IdempotencyBase.metadata]
    if _lark_in_same_db(main_url):
        targets.append(LarkBase.metadata)
    return targets


# langgraph 自管的表：不在本项目的 metadata 里，但 `setup()` 会在库里真实建出来。
# 不过滤的话，下一次 autogenerate 会把它们当成「库里多余的表」生成 op.drop_table ——
# 未经审阅执行 upgrade 就会把长期记忆/checkpoint 删掉。
_LANGGRAPH_TABLES = frozenset(
    {
        "store",
        "store_vectors",
        "store_migrations",
        "checkpoints",
        "checkpoint_blobs",
        "checkpoint_writes",
        "checkpoint_migrations",
    }
)


def _include_name(name: str, type_: str, parent_names: dict) -> bool:
    """autogenerate 的名字级过滤：只让本项目的表参与 diff。

    WHY 用 include_name 而非 include_object：这里只需要按表名判断，不需要拿到
    反射出的 Table 对象；`type_ == "table"` 覆盖新增/删除两个方向，子对象
    （列/索引）随表一起被排除。
    """
    if type_ == "table":
        return name not in _LANGGRAPH_TABLES
    return True


def run_migrations_offline() -> None:
    """离线模式（`alembic upgrade head --sql`）：不建 engine，只输出 SQL 文本。"""
    url = _database_url()
    context.configure(
        url=url,
        target_metadata=_target_metadata(url),
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
        include_name=_include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    url = _database_url()
    context.configure(
        connection=connection,
        target_metadata=_target_metadata(url),
        compare_type=True,  # 列类型变更也纳入 diff
        compare_server_default=True,  # 服务端默认值变更也纳入
        include_name=_include_name,  # 第三方自管的表不参与 diff
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """在线模式：自建 async engine（URL 来自 settings，而非 ini）。"""
    connectable = create_async_engine(_database_url(), poolclass=NullPool)
    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    # Windows 专属：Python 3.8+ 默认 ProactorEventLoop，而 psycopg 的异步连接只支持
    # SelectorEventLoop，不切换会抛 `Psycopg cannot use the 'ProactorEventLoop'`。
    # 容器（Linux）默认就是 Selector，此分支不生效 —— 仅为本地开发可用。
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
