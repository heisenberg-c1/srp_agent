"""LLM 超时：总时长闸必须归一为 llm_error.timeout；块间隔闸必须真的被传进模型。"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from pydantic import SecretStr

from agent.core.config import LLMConfig
from agent.errors import LLM_ERROR_TIMEOUT, LLMError
from agent.llm import LLMService


class _DrippingModel(BaseChatModel):
    """每 interval 秒吐一块的假模型（模拟「一直有块但总量超限」）。"""

    interval: float = 0.02

    @property
    def _llm_type(self) -> str:
        return "dripping"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for _ in range(1000):
            await asyncio.sleep(self.interval)
            yield ChatGenerationChunk(message=AIMessageChunk(content="x"))


async def test_total_timeout() -> None:
    cfg = LLMConfig(api_key=SecretStr("k"), total_timeout=0.1)
    svc = LLMService(cfg, chat_model=_DrippingModel(interval=0.02))
    with pytest.raises(LLMError) as excinfo:
        async for _ in svc.astream_text("你好"):
            pass
    assert excinfo.value.code == LLM_ERROR_TIMEOUT


def test_chunk_timeout_reaches_the_model() -> None:
    """块间隔闸是 langchain 的字段：必须真的传进去，否则等于没有。

    WHY 单独断言：这个字段藏在 ChatOpenAI 里、默认 120s，删掉构造参数不会有任何
    报错，只会静默退回默认值 —— 只能靠测试守住。
    """
    cfg = LLMConfig(api_key=SecretStr("k"), stream_chunk_timeout=30.0)
    model = LLMService(cfg).chat_model
    assert model.stream_chunk_timeout == 30.0
