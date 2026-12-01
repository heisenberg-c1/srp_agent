"""幂等键存储（`idempotency_keys` 表；dev=SQLite / prod=Postgres）。

WHY key 带 user_id 前缀：`Idempotency-Key` 由客户端生成，两个用户撞同一个
字符串是必然事件；不加前缀，A 的响应会被 B 重放到（既是数据泄漏，也是逻辑错误）。
"""

from __future__ import annotations
import logging
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Protocol
from uuid import uuid4

from sqlalchemy import JSON, DateTime, Index, Integer, Text, delete, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from shared.db import new_engine
from shared.schema import schema_managed_by_alembic

logger = logging.getLogger(__name__)

IDEMPOTENCY_EXPIRES_INDEX = "ix_idempotency_keys_expires"
STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"
# 每 N 次 acquire 顺带清一次过期行（没有 TTL sweeper，靠低频机会式清理）。
_PURGE_EVERY = 256

# dev 无 DATABASE_URL 时的兜底：**文件型** SQLite，不能用 `:memory:`。
# 两个理由：
# ① 幂等状态必须跨连接/跨重启存活（与 lark 绑定域 `.lark.db` 同因）；
# ② `:memory:` 走 StaticPool（单连接共享），并发 acquire 会落在同一个事务里，
#    主键唯一约束**不生效** —— 实测 5 个协程并发抢同一 key，`:memory:` 下出现
#    2 个 NEW（两个请求都往下跑，等于没幂等），文件型下正确收敛为 1 NEW + 4 IN_PROGRESS。
DEV_IDEMPOTENCY_DSN = "sqlite+aiosqlite:///./.idempotency.db"

class IdempotencyDecision(StrEnum):
    """一次 acquire 的裁决结果（四个分支对应四种 HTTP 行为）。"""

    NEW = "new"
    REPLAY = "replay"
    IN_PROGRESS = "in_progress"
    MISMATCH = "mismatch"



class IdempotencyStore(Protocol):
    """幂等键存储契约（结构型协议；测试可注入假实现）。"""

    async def acquire(
        self, *, key: str, user_id: str, request_hash: str, trace_id: str | None = None
    ) -> tuple[IdempotencyDecision, dict[str, Any] | None]:
        """尝试占位；返回 (决策, 缓存响应)。"""

    async def complete(
        self, *, key: str, response: dict[str, Any], status_code: int = 200
    ) -> None:
        """标记完成并写入可重放的响应体。"""

    async def abort(self, *, key: str) -> None:
        """释放占位（执行失败时调用，让客户端可以立刻重试）。"""

    async def setup(self) -> None:
        """幂等建表（装配期调用一次）。"""

    async def aclose(self) -> None:
        """关闭连接池。"""

class _Base(DeclarativeBase):
    """SQLAlchemy declarative 基类（幂等表所属；独立 metadata）。"""


class IdempotencyRow(_Base):
    """`idempotency_keys` 表行模型。

    `key` = `f"{user_id}:{client_key}"`（见模块 docstring 的 WHY）；
    `owner` 是占位者标识（trace_id 优先，便于按 trace 对账），
    它同时承担「僵尸锁抢占」的乐观并发条件 —— 用字符串而不是时间戳做条件，
    是因为 SQLite 的 aware/naive 时间往返会丢 tz，等值比较才跨方言可靠。
    """

    __tablename__ = "idempotency_keys"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, nullable=False)
    request_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    owner: Mapped[str] = mapped_column(Text, nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False, default=200)
    response: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (Index(IDEMPOTENCY_EXPIRES_INDEX, expires_at),)


class SQLAlchemyIdempotencyStore:
    """SQLAlchemy 实现的幂等键存储（同一实现服务 dev/prod）。"""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        engine: AsyncEngine | None = None,
        ttl_s: float = 300.0,
    ) -> None:
        self._engine = engine or new_engine(database_url)
        self._factory = async_sessionmaker(self._engine, expire_on_commit=False)
        self._owns_engine = engine is None
        self._ttl_s = ttl_s
        self._ops = 0

    async def acquire(
        self, *, key: str, user_id: str, request_hash: str, trace_id: str | None = None
    ) -> tuple[IdempotencyDecision, dict[str, Any] | None]:
        """占位或给出重放/冲突决策。

        两轮循环的上界是 2：第一轮正常走；若插入撞唯一约束（并发对手刚占位），
        第二轮重读一次按「已存在」判定 —— 不再重试第三次，因为对手此刻一定是
        in_progress，再读也是同一个结论。
        """
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=self._ttl_s)
        owner = trace_id or uuid4().hex
        await self._maybe_purge(now)

        for _ in range(2):
            async with self._factory() as session:
                row = await session.get(IdempotencyRow, key)
                if row is None:
                    session.add(
                        IdempotencyRow(
                            key=key,
                            user_id=user_id,
                            request_hash=request_hash,
                            status=STATUS_IN_PROGRESS,
                            owner=owner,
                            status_code=200,
                            created_at=now,
                            expires_at=expires,
                        )
                    )
                    try:
                        await session.commit()
                    except IntegrityError:
                        # 并发抢同一个 key：主键唯一约束就是仲裁点（不需要额外锁）。
                        await session.rollback()
                        continue
                    return IdempotencyDecision.NEW, None

                if row.request_hash != request_hash:
                    # 同 key 不同请求体：绝不能放行（否则会把别人的结果重放给这次请求）。
                    return IdempotencyDecision.MISMATCH, None
                if row.status == STATUS_COMPLETED:
                    return IdempotencyDecision.REPLAY, dict(row.response or {})
                if _to_utc(row.expires_at) > now:
                    return IdempotencyDecision.IN_PROGRESS, None

                # 僵尸占位（进程崩溃留下的 in_progress 已过期）→ 条件更新抢占。
                taken = await session.execute(
                    update(IdempotencyRow)
                    .where(
                        IdempotencyRow.key == key,
                        IdempotencyRow.status == STATUS_IN_PROGRESS,
                        IdempotencyRow.owner == row.owner,
                    )
                    .values(owner=owner, created_at=now, expires_at=expires)
                )
                await session.commit()
                if taken.rowcount == 1:
                    return IdempotencyDecision.NEW, None
                return IdempotencyDecision.IN_PROGRESS, None

        return IdempotencyDecision.IN_PROGRESS, None

    async def complete(
        self, *, key: str, response: dict[str, Any], status_code: int = 200
    ) -> None:
        """标记完成并落响应体；TTL 从**完成时刻**重新计时（长回答不吃占位窗口）。"""
        expires = datetime.now(UTC) + timedelta(seconds=self._ttl_s)
        async with self._factory() as session:
            await session.execute(
                update(IdempotencyRow)
                .where(
                    IdempotencyRow.key == key,
                    IdempotencyRow.status == STATUS_IN_PROGRESS,
                )
                .values(
                    status=STATUS_COMPLETED,
                    response=response,
                    status_code=status_code,
                    expires_at=expires,
                )
            )
            await session.commit()

    async def abort(self, *, key: str) -> None:
        """删掉占位行（只删 in_progress，绝不误删已完成的缓存）。"""
        async with self._factory() as session:
            await session.execute(
                delete(IdempotencyRow).where(
                    IdempotencyRow.key == key,
                    IdempotencyRow.status == STATUS_IN_PROGRESS,
                )
            )
            await session.commit()

    async def setup(self) -> None:
        """建表（装配期调用一次）：Postgres 由 Alembic 负责，SQLite 仍 create_all。"""
        if schema_managed_by_alembic(self._engine):
            return
        async with self._engine.begin() as conn:
            await conn.run_sync(_Base.metadata.create_all)

    async def aclose(self) -> None:
        if self._owns_engine:
            await self._engine.dispose()

    async def _maybe_purge(self, now: datetime) -> None:
        """低频清理过期行（1/256 概率）。失败只记日志：清理不该反噬主链路。"""
        self._ops += 1
        if self._ops % _PURGE_EVERY != 0:
            return
        try:
            async with self._factory() as session:
                await session.execute(delete(IdempotencyRow).where(IdempotencyRow.expires_at < now))
                await session.commit()
        except Exception as exc:  # noqa: BLE001 - 清理失败不影响幂等语义
            logger.warning("幂等键清理失败：%s", exc)


def _to_utc(value: datetime) -> datetime:
    """时区规整：naive 视为 UTC，与写入端同口径。"""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)

def build_idempotency_store(
    database_url: str | None = None,
    *,
    engine: AsyncEngine | None = None,
    ttl_s: float = 300.0,
) -> SQLAlchemyIdempotencyStore:
    """统一构造：有 DSN → Postgres；无 → **文件型** SQLite（不能用 :memory:，见上）。"""
    return SQLAlchemyIdempotencyStore(
        database_url or DEV_IDEMPOTENCY_DSN, engine=engine, ttl_s=ttl_s
    )