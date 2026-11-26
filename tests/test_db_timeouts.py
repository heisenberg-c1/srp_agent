"""数据库超时注入：只对 Postgres 生效，两个参数都不能编错。"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import create_async_engine

from shared.db import normalize_dsn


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
