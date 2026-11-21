"""数据库 schema 归属裁决：这一次该由谁建表。"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncEngine


def schema_managed_by_alembic(engine: AsyncEngine) -> bool:
    """真实库（Postgres）的表结构归 Alembic；SQLite 仍由 `create_all` 自建。

    判据是**方言**而非"有没有 DSN"，理由：

    - Postgres 是唯一会被 Alembic 迁移的库
      所以它的表结构必须只有迁移一个来源，否则 `create_all` 会悄悄补上迁移漏掉的表，
      把"迁移写漏了"变成"运行期查不到列"；
    - SQLite 是 dev 降级与测试隔离用的（`:memory:` / 临时文件），生命周期短、不进迁移链，
      没有 `create_all` 就完全没表 —— 测试会全线失败。

    """
    return engine.dialect.name != "sqlite"
