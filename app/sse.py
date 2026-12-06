"""SSE 帧编码（协议层，零业务）。

只做「事件 → 字节」。三个生产级细节在这里收口：
- `id:` 让客户端可续传（Last-Event-ID）；
- `retry:` 给原生 EventSource 一个重连间隔建议（fetch 客户端须自行退避）；
- `data:` 按行拆分（协议规定一行一个 data；JSON 不含裸换行，但 str 载荷可能含）。
"""

from __future__ import annotations

import json
import time

from pydantic import BaseModel

__all__ = ["decode_event_id", "encode_event_id", "sse_frame", "sse_ping"]


def sse_frame(
    event: str,
    data: object,
    *,
    event_id: str | None = None,
    retry_ms: int | None = None,
) -> str:
    """编码一条 SSE 帧：`[retry]` + `[id]` + `event:` + `data:`（可多行），空行结尾。

    WHY `default=str`：载荷里偶尔混进 datetime/Decimal（Pydantic 已 dump 过一遍，
    这里是防御），宁可序列化成字符串，也不能让一帧编码异常打断整条流。
    """
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="json")
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)

    lines: list[str] = []
    if retry_ms is not None:
        lines.append(f"retry: {retry_ms}")
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    # 协议：多行 data 必须拆成多个 data: 行，客户端会按 \n 拼回。
    for line in payload.split("\n"):
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


def sse_ping(*, ts_ms: int | None = None) -> str:
    """心跳帧：命名事件 + 时间戳，**不带 id**。

    WHY 不带 id：`id:` 会推进客户端的 Last-Event-ID 游标。心跳若带 id，游标就停在
    一个没有业务含义的位置，重连时的重放边界会越过断线瞬间那几帧业务数据 → 永久丢失。
    心跳是噪声，不该参与游标。

    WHY 用命名事件而不是注释帧（`: ping`）：本项目的帧编码恒为 `event:` + `data:`，
    前端解析器按这两行取值；纯注释帧会让解析器拿到一个「无 event 无 data」的帧，
    得在前端额外加一条 if 才能跳过。命名事件在现有解析器里天然走 default 分支。
    （若前端是标准 EventSource，注释帧更优——它连事件都不会派发。）
    """
    ts = ts_ms if ts_ms is not None else int(time.time() * 1000)
    # 注意：外层必须用单引号 + 双写花括号 —— f-string 里 `{"ts": ...}` 会被解析成
    # 格式说明符（`:` 之后是 spec），Python 直接抛「Space not allowed in string
    # format specifier」。这里要输出的是字面量 JSON，不是格式化表达式。
    return f'event: ping\ndata: {{"ts": {ts}}}\n\n'


def encode_event_id(turn_id: str, seq: int) -> str:
    """帧游标：`{turn_id}:{seq}`。turn_id 放这里，客户端只需回传一个头。"""
    return f"{turn_id}:{seq}"


def decode_event_id(raw: str | None) -> tuple[str | None, int]:
    """解析 `Last-Event-ID` → (turn_id, seq)。

    非法/缺失一律退化为 (None, -1) = 从头重放：宁可多发几帧，也不要因为一个畸形头
    让用户看到空白。
    """
    if not raw:
        return None, -1
    raw = raw.strip()
    if ":" in raw:
        # rpartition：按**最后一个**冒号切，防止 turn_id 里出现冒号时把 seq 切错。
        turn_id, _, tail = raw.rpartition(":")
        try:
            return turn_id, int(tail)
        except ValueError:
            return None, -1
    try:
        return None, int(raw)
    except ValueError:
        return None, -1
