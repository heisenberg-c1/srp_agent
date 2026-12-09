"""数据库超时注入：只对 Postgres 生效，两个参数都不能编错。"""

from __future__ import annotations

import pytest
from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy.ext.asyncio import create_async_engine

from shared.db import libpq_dsn, normalize_dsn


def test_postgres_dsn_gets_all_guards() -> None:
    dsn = normalize_dsn("postgres://u:p@h:5432/db")
    assert dsn is not None and dsn.startswith("postgresql+psycopg://")
    assert "connect_timeout=5" in dsn
    assert "statement_timeout%3D5000" in dsn
    assert "lock_timeout%3D3000" in dsn
    assert "idle_in_transaction_session_timeout%3D15000" in dsn
    # 空格被 urlencode 成 '+' 的话 libpq 不认，连接期才炸 —— 必须在这一层拦住。
    # 只检查 query 段：scheme 本身是 `postgresql+psycopg`，天然带一个 '+'。
    assert "+" not in dsn.split("?", 1)[1]


def test_options_reach_psycopg() -> None:
    engine = create_async_engine(normalize_dsn("postgresql://u:p@h:5432/db") or "")
    _, kwargs = engine.dialect.create_connect_args(engine.url)
    assert kwargs["connect_timeout"] == "5"
    assert kwargs["options"] == (
        "-c statement_timeout=5000 -c lock_timeout=3000"
        " -c idle_in_transaction_session_timeout=15000"
    )


def test_existing_params_not_duplicated() -> None:
    dsn = normalize_dsn("postgresql://u:p@h:5432/db?options=-c%20statement_timeout%3D60000")
    assert dsn is not None
    assert dsn.count("options=") == 1
    assert "connect_timeout=5" in dsn  # 另一个参数仍要注入


def test_sqlite_untouched() -> None:
    assert normalize_dsn("sqlite+aiosqlite:///./x.db") == "sqlite+aiosqlite:///./x.db"


# —— DSN 形态：SQLAlchemy 方言 vs libpq ——
# 这两条是一对：后者证明"转换"是必需的，不是可选美化。


def test_normalize_dsn_form_is_rejected_by_psycopg() -> None:
    """`normalize_dsn()` 的产出喂给 psycopg 会直接炸 —— 这就是线上建连失败的根因。

    psycopg 只认 `postgresql://` 前缀；带 `+psycopg` 时它退化成关键字式 conninfo 解析，
    把整串当成参数名。用真实解析器断言，避免"看起来像能用"。
    """
    with pytest.raises(ProgrammingError):
        conninfo_to_dict(normalize_dsn("postgresql://u:p@h:5432/db") or "")


def test_libpq_dsn_is_accepted_by_psycopg_and_keeps_guards() -> None:
    """`libpq_dsn()` 摘掉方言标记后，psycopg 能解析，且超时护栏一条不少。"""
    dsn = libpq_dsn("postgresql://u:p@h:5432/db")
    assert dsn is not None and dsn.startswith("postgresql://")
    assert "+psycopg" not in dsn

    params = conninfo_to_dict(dsn)
    assert params["host"] == "h"
    assert params["dbname"] == "db"
    # 护栏必须随 DSN 一起过来：langgraph 的 from_conn_string 不暴露任何连接参数。
    assert params["connect_timeout"] == "5"
    assert "statement_timeout=5000" in params["options"]
    assert "lock_timeout=3000" in params["options"]


def test_libpq_dsn_keeps_non_postgres() -> None:
    """SQLite 等非 Postgres DSN 原样返回（本函数对任意输入都不炸）。"""
    assert libpq_dsn("sqlite+aiosqlite:///./x.db") == "sqlite+aiosqlite:///./x.db"
    assert libpq_dsn(None) is None
    assert libpq_dsn("") is None


async def test_memory_factory_hands_langgraph_a_libpq_dsn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """调用点守卫：工厂交给 store/saver 的串必须是 libpq 形态。

    WHY 单列：`libpq_dsn` 写对了但调用点忘了用，故障完全一样。这条把两者绑在一起。
    """
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from langgraph.store.postgres.aio import AsyncPostgresStore

    from agent.core.config import AgentFrameworkConfig
    from agent.memory import factory as factory_mod

    captured: list[str] = []

    class _Fake:
        """store / saver 的最小替身：只提供 setup 与 async CM 协议。"""

        async def setup(self) -> None:
            return None

        async def __aenter__(self) -> _Fake:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

    def _capture(dsn: str, *args: object, **kwargs: object) -> _Fake:
        captured.append(dsn)
        return _Fake()

    monkeypatch.setattr(AsyncPostgresStore, "from_conn_string", _capture)
    monkeypatch.setattr(AsyncPostgresSaver, "from_conn_string", _capture)

    backends = await factory_mod.build_memory_backends(
        AgentFrameworkConfig.get_default(),
        database_url="postgresql://u:p@h:5432/db",
    )
    await backends.aclose()

    assert len(captured) == 2  # store + saver 各一次
    for dsn in captured:
        assert dsn.startswith("postgresql://"), dsn
        assert "+psycopg" not in dsn
        conninfo_to_dict(dsn)  # 真实解析器放行，才算真的能用
