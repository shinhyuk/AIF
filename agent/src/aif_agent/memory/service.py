"""통화 한 건과 기억을 잇는다.

- 시작: 사실 전체 + 최근 통화 요약 3개 + 다가오는 일정을 시스템 프롬프트에 넣는다.
- 통화 중: 사용자 말과 관련된 기억을 벡터 검색해 그 턴에만 덧붙인다.
- 종료: 대화 텍스트를 저장하고, LLM으로 요약·사실·일정을 뽑아 기억을 갱신한다.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from aif_agent.memory.embed import Embedder
from aif_agent.memory.extract import Extraction, Extractor, build_request, parse_due
from aif_agent.memory.prompt import format_memory, format_recall
from aif_agent.memory.store import Memory, MemoryStore

logger = logging.getLogger("aif.memory")


def tz() -> ZoneInfo:
    return ZoneInfo(os.getenv("AIF_TIMEZONE") or "Asia/Seoul")


@dataclass
class CallMemory:
    """한 통화 동안의 기억 상태."""

    store: MemoryStore
    embedder: Embedder
    companion_id: int
    call_id: int
    persona_name: str
    shown: set[int] = field(default_factory=set)  # 이미 프롬프트에 들어간 기억 id
    facts: list[Memory] = field(default_factory=list)
    events: list[Memory] = field(default_factory=list)
    episodes: list[Memory] = field(default_factory=list)

    @classmethod
    async def open(
        cls, store: MemoryStore, embedder: Embedder, *, identity: str, persona: str,
        persona_name: str, room: str, direction: str = "in",
        channel: str = "app",
    ) -> CallMemory:
        cid = await store.companion_for(identity, persona)
        call_id = await store.start_call(cid, room, direction, channel)
        cm = cls(store, embedder, cid, call_id, persona_name)
        cm.facts = await store.facts(cid)
        cm.episodes = await store.episodes(cid, 3)
        cm.events = await store.events(cid)
        cm.shown = {m.id for m in cm.facts + cm.episodes + cm.events}
        return cm

    def prompt_section(self) -> str:
        return format_memory(self.facts, self.episodes, self.events, now=datetime.now(tz()))

    async def recall(self, text: str, *, k: int = 3, min_sim: float = 0.3) -> str | None:
        """사용자 말과 관련 있는데 아직 프롬프트에 없는 기억 (주로 오래된 통화 요약)."""
        if len(text.strip()) < 4:
            return None
        [emb] = await self.embedder.embed([text])
        hits = await self.store.search(self.companion_id, emb, k=k, min_sim=min_sim, exclude=self.shown)
        if not hits:
            return None
        self.shown.update(m.id for m, _ in hits)
        logger.info("recall %s", [(m.id, round(s, 2)) for m, s in hits])
        return format_recall([m for m, _ in hits])

    async def finish(
        self, transcript: list[tuple[str, str, datetime]], extractor: Extractor, *, reason: str = ""
    ) -> Extraction | None:
        await self.store.add_utterances(self.call_id, transcript)
        await self.store.end_call(self.call_id, reason)
        if not any(s == "user" for s, _, _ in transcript):
            return None
        now = datetime.now(tz())
        # 통화 중 바뀌었을 수 있으니 최신 상태로 다시 읽는다
        facts = await self.store.facts(self.companion_id)
        events = await self.store.events(self.companion_id)
        request = build_request(
            [(s, t) for s, t, _ in transcript], facts, events, now=now, persona_name=self.persona_name
        )
        ex = await extractor.extract(request)
        if ex is not None:
            await apply_extraction(self.store, self.embedder, self.companion_id, self.call_id, ex, tz())
        return ex


async def apply_extraction(
    store: MemoryStore, embedder: Embedder, companion_id: int, call_id: int, ex: Extraction, zone: ZoneInfo
) -> dict[str, int]:
    """추출 결과를 저장소에 반영한다. LLM 출력이므로 id는 이 친구의 기억인지 확인한 뒤에만 쓴다."""
    ref_ids = [op.id for op in [*ex.facts, *ex.events] if op.id is not None]
    owned = await store.owned_ids(companion_id, ref_ids) if ref_ids else set()

    # 임베딩이 필요한 문장을 한 번에 계산
    texts: list[str] = []
    if ex.summary.strip():
        texts.append(ex.summary.strip())
    texts += [op.content.strip() for op in ex.facts if op.op in ("add", "update") and op.content.strip()]
    texts += [op.content.strip() for op in ex.events if op.op in ("add", "update") and op.content.strip()]
    uniq = list(dict.fromkeys(texts))  # 같은 문장은 한 번만
    vecs = dict(zip(uniq, await embedder.embed(uniq))) if uniq else {}

    counts = {"episode": 0, "fact_add": 0, "fact_update": 0, "fact_remove": 0, "event_add": 0, "event_update": 0}
    if ex.summary.strip():
        content = f"{ex.summary.strip()} (분위기: {ex.mood.strip()})" if ex.mood.strip() else ex.summary.strip()
        await store.add(
            companion_id, "episode", content, vecs.get(ex.summary.strip()),
            salience=min(max(ex.salience, 0.0), 1.0), call_id=call_id,
        )
        counts["episode"] += 1

    for op in ex.facts:
        text = op.content.strip()
        if op.op == "add" and text:
            await store.add(companion_id, "fact", text, vecs.get(text), call_id=call_id)
            counts["fact_add"] += 1
        elif op.op == "update" and op.id in owned and text:
            await store.update(op.id, content=text, embedding=vecs.get(text))
            counts["fact_update"] += 1
        elif op.op == "remove" and op.id in owned:
            await store.update(op.id, status="archived")
            counts["fact_remove"] += 1

    for op in ex.events:
        text = op.content.strip()
        due = parse_due(op.due_at, zone)
        if op.op == "add" and text:
            await store.add(companion_id, "event", text, vecs.get(text), due_at=due, call_id=call_id)
            counts["event_add"] += 1
        elif op.id in owned:
            if op.op == "update":
                await store.update(op.id, content=text or None, embedding=vecs.get(text), due_at=due)
            else:  # done | cancel
                await store.update(op.id, status="done" if op.op == "done" else "cancelled")
            counts["event_update"] += 1
    logger.info("memory updated %s", counts)
    return counts
