"""측정 전용 고정 지연 LLM 스텁.

실제 LLM을 쓸 수 없을 때(키 없음) STT·TTS·턴 감지 구간만 비교하려고 쓴다.
AIF_LLM_STUB=<첫 토큰까지 초> 로 켠다. 이 스텁으로 잰 total은 관문 A 판정에 쓰지 않는다.
"""

from __future__ import annotations

import asyncio
import itertools
import uuid

from livekit.agents import llm
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

_REPLIES = [
    "아 진짜? 그래서 어떻게 됐어?",
    "헐, 그거 좀 힘들었겠다.",
    "오 괜찮네. 나도 그거 좋아해.",
    "음, 그럴 수 있지. 너는 어떻게 하고 싶은데?",
]


class StubLLM(llm.LLM):
    def __init__(self, ttft: float) -> None:
        super().__init__()
        self._ttft = ttft
        self._cycle = itertools.cycle(_REPLIES)

    @property
    def model(self) -> str:
        return f"stub-{self._ttft:.2f}s"

    @property
    def provider(self) -> str:
        return "stub"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools=None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **_kwargs,
    ) -> llm.LLMStream:
        return _StubStream(
            self, next(self._cycle), chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class _StubStream(llm.LLMStream):
    def __init__(self, stub: StubLLM, text: str, **kwargs) -> None:
        super().__init__(stub, **kwargs)
        self._text = text
        self._ttft = stub._ttft

    async def _run(self) -> None:
        rid = uuid.uuid4().hex
        await asyncio.sleep(self._ttft)
        for word in self._text.split(" "):
            self._event_ch.send_nowait(
                llm.ChatChunk(id=rid, delta=llm.ChoiceDelta(role="assistant", content=word + " "))
            )
            await asyncio.sleep(0.02)
