"""SSE 帧编码（协议层，零业务）。

只做「事件 → 字节」。三个生产级细节在这里收口：
- `id:` 让客户端可续传（Last-Event-ID）；
- `retry:` 给原生 EventSource 一个重连间隔建议（fetch 客户端须自行退避）；
- `data:` 按行拆分（协议规定一行一个 data；JSON 不含裸换行，但 str 载荷可能含）。
"""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel

__all__ = ["sse_frame", "sse_ping", "encode_event_id", "decode_event_id"]

def sse_frame(event: str, data: object, *, event_id: str | None = None, retry_ms: int | None = None) -> str:
    """编码一条 SSE 帧：`event:` + `data:`，空行结尾（前端按 `\n\n` 切帧）。"""
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="json")
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
    
    lines: list[str] = []
    if retry_ms is not None:
        lines.append(f"retry: {retry_ms}")
    if event_id is not None:
        lines.append(f"id: {event_id}")

    lines.append(f"event: {event}")
    for line in payload.split("\n"):
        lines.append(f"data: {line}")
    
    return "\n".join(lines) + "\n\n"

def sse_ping(*, ts_ms: int | None = None) -> str:
    ts = ts_ms if ts_ms is not None else int(time.time() * 1000)
    return f"event: ping\ndata: {"ts": {ts}}\n\n"

def encode_event_id(turn_id: str, seq: int) -> str:
    return f"{turn_id}:{seq}"

def decode_event_id(raw: str | None) -> tuple[str | None, int]:
    if not raw:
        return None, -1
    raw = raw.strip()
    if ":" in raw:
        turn_id, _, tail = raw.partition(":")
        try:
            return turn_id, int(tail)
        except ValueError:
            return None, -1
    try:
        return None, int(raw)
    except ValueError:
        return None, -1

