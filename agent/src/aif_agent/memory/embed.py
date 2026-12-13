"""기억 검색용 임베딩. STT/TTS처럼 OpenAI 호환 base_url로 붙여 자체 호스팅으로 바꿀 수 있게 한다."""

from __future__ import annotations

import os

from openai import AsyncOpenAI


class Embedder:
    def __init__(self) -> None:
        self.model = os.getenv("AIF_EMBED_MODEL") or "text-embedding-3-small"
        self.dim = int(os.getenv("AIF_EMBED_DIM") or 1536)
        self._client = AsyncOpenAI(base_url=os.getenv("AIF_EMBED_BASE_URL") or None)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.embeddings.create(model=self.model, input=texts, dimensions=self.dim)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
