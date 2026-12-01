"""幂等键的 HTTP 语义：header 校验、请求指纹、决策 → 错误码。

与 `shared/idempotency.py` 分层：那边只认「key / hash / 状态」，
这边才认「HTTP 头长什么样、错误码叫什么」——存储层因此可以脱离 FastAPI 单测。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

from app.errors import (
    IDEMPOTENCY_IN_PROGRESS,
    IDEMPOTENCY_KEY_INVALID,
    IDEMPOTENCY_KEY_REUSED,
    APIError,
)
from shared.idempotency import IdempotencyDecision, IdempotencyStore

logger = logging.getLogger(__name__)

# 请求头名（客户端与文档必须一致；大小写不敏感由 HTTP 层保证）。
IDEMPOTENCY_HEADER = "Idempotency-Key"


# 允许的 key 形态：8~128 位、只允许 URL 安全字符。
# WHY 设长度下限：'1'、'a' 这种 key 极易碰撞，碰撞的后果是「别人的结果被重放」。
_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")


def normalize_idempotency_key(raw: str | None) -> str | None:
    """校验并归一 `Idempotency-Key`；未提供返回 None（= 不启用幂等）。"""
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    if not _KEY_PATTERN.fullmatch(value):
        raise APIError(
            IDEMPOTENCY_KEY_INVALID,
            "Idempotency-Key 只允许 [A-Za-z0-9._:-]，长度 8~128",
            status_code=400,
        )
    return value


def request_fingerprint(**fields: Any) -> str:
    """请求体指纹：同一 key 换了内容必须能被识别出来。

    `sort_keys` + 紧凑分隔符保证同样的输入永远得到同样的串；
    `ensure_ascii=False` 让中文按 UTF-8 编码。
    """
    canonical = json.dumps(
        fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyService:
    """路由层唯一入口：把存储决策翻译成「返回缓存」或「抛 409/422」。

    `store=None`（`IDEMPOTENCY_ENABLED=false`）时全部退化为 no-op —— 路由不需要
    到处写 `if settings.idempotency_enabled`，配置开关只影响装配层。
    """

    def __init__(self, store: IdempotencyStore | None) -> None:
        self._store = store

    async def begin(
        self, *, key: str, user_id: str, fingerprint: str, trace_id: str | None = None
    ) -> dict[str, Any] | None:
        """返回 None = 可以继续执行；返回 dict = 直接重放这份响应。"""
        if self._store is None:
            return None
        decision, cached = await self._store.acquire(
            key=_scoped(key, user_id),
            user_id=user_id,
            request_hash=fingerprint,
            trace_id=trace_id,
        )
        if decision is IdempotencyDecision.REPLAY:
            logger.info("幂等重放命中：key=%s", key)
            return cached
        if decision is IdempotencyDecision.IN_PROGRESS:
            raise APIError(
                IDEMPOTENCY_IN_PROGRESS,
                "同一 Idempotency-Key 的请求正在处理中，请稍后重试",
                status_code=409,
                headers={"Retry-After": "2"},
            )
        if decision is IdempotencyDecision.MISMATCH:
            raise APIError(
                IDEMPOTENCY_KEY_REUSED,
                "同一 Idempotency-Key 被用于不同的请求内容",
                status_code=422,
            )
        return None

    async def complete(
        self, *, key: str, user_id: str, response: dict[str, Any]
    ) -> None:
        if self._store is None:
            return
        await self._store.complete(key=_scoped(key, user_id), response=response)

    async def abort(self, *, key: str, user_id: str) -> None:
        if self._store is None:
            return
        await self._store.abort(key=_scoped(key, user_id))


def _scoped(key: str, user_id: str) -> str:
    """把客户端 key 收敛到用户命名空间（见 shared/idempotency.py 的 WHY）。"""
    return f"{user_id}:{key}"