import asyncio
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from aif_agent.memory.extract import EventOp, Extraction, FactOp, build_request, parse_due
from aif_agent.memory.prompt import format_memory
from aif_agent.memory.service import apply_extraction
from aif_agent.memory.store import Memory
from aif_agent.persona import persona_display_name

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 12, 13, 20, 0, tzinfo=KST)  # 일요일


def mem(id, type, content, *, due=None, created=NOW):
    return Memory(id=id, type=type, content=content, salience=0.5, due_at=due, status="active", created_at=created)


def test_first_call_prompt_says_no_memory():
    assert "처음 통화" in format_memory([], [], [], now=NOW)


def test_prompt_includes_facts_episodes_and_relative_dates():
    text = format_memory(
        [mem(1, "fact", "여동생 이름은 민지다")],
        [mem(2, "episode", "회사 일로 지쳐 있었다", created=NOW - timedelta(days=3))],
        [mem(3, "event", "최종 면접", due=NOW + timedelta(days=2)),
         mem(4, "event", "치과 예약", due=NOW - timedelta(days=1))],
        now=NOW,
    )
    assert "여동생 이름은 민지다" in text
    assert "3일 전: 회사 일로 지쳐 있었다" in text
    assert "12월 15일(화), 2일 뒤" in text
    assert "1일 지남" in text


def test_build_request_shows_ids_and_call_time():
    req = build_request(
        [("user", "나 다음 주 화요일에 면접 있어"), ("assistant", "오 진짜?")],
        [mem(7, "fact", "회사원이다")], [], now=NOW, persona_name="하루",
    )
    assert "id=7: 회사원이다" in req
    assert "2026-12-13 20:00 (일요일" in req
    assert "사용자: 나 다음 주 화요일에 면접 있어" in req and "하루: 오 진짜?" in req


def test_parse_due():
    assert parse_due("2026-12-15", KST) == datetime(2026, 12, 15, 9, 0, tzinfo=KST)
    assert parse_due("2026-12-15T14:30", KST) == datetime(2026, 12, 15, 14, 30, tzinfo=KST)
    assert parse_due("다음주", KST) is None
    assert parse_due(None, KST) is None


def test_persona_display_name():
    assert persona_display_name("haru") == "하루"


class FakeEmbedder:
    dim = 3

    async def embed(self, texts):
        return [[1.0, 0.0, float(len(t))] for t in texts]


class FakeStore:
    def __init__(self, owned):
        self.owned = owned
        self.added, self.updated = [], []

    async def owned_ids(self, companion_id, ids):
        return {i for i in ids if i in self.owned}

    async def add(self, companion_id, type, content, embedding, **kw):
        self.added.append((type, content, kw.get("due_at")))
        return len(self.added)

    async def update(self, memory_id, **kw):
        self.updated.append((memory_id, kw))


def test_apply_extraction_ignores_ids_of_other_companions():
    store = FakeStore(owned={10, 11})
    ex = Extraction(
        summary="면접 걱정을 이야기했다", mood="긴장", salience=0.8,
        facts=[
            FactOp(op="add", id=None, content="여동생 이름은 민지다"),
            FactOp(op="update", id=10, content="판교로 이직했다"),
            FactOp(op="remove", id=999, content=""),  # 남의 기억 id: 무시
        ],
        events=[
            EventOp(op="add", id=None, content="최종 면접", due_at="2026-12-15"),
            EventOp(op="done", id=11, content="치과 예약", due_at=None),
        ],
    )
    counts = asyncio.run(apply_extraction(store, FakeEmbedder(), 1, 5, ex, KST))
    assert counts == {"episode": 1, "fact_add": 1, "fact_update": 1, "fact_remove": 0,
                      "event_add": 1, "event_update": 1}
    assert ("episode", "면접 걱정을 이야기했다 (분위기: 긴장)", None) in store.added
    assert ("event", "최종 면접", datetime(2026, 12, 15, 9, 0, tzinfo=KST)) in store.added
    assert (11, {"status": "done"}) in store.updated
    assert all(mid != 999 for mid, _ in store.updated)


DSN = os.getenv("AIF_TEST_DATABASE_URL", "postgresql://aif:aif@localhost:5432/aif")


def test_store_roundtrip_against_postgres():
    """docker compose의 postgres가 떠 있을 때만 돈다."""
    from aif_agent.memory.store import MemoryStore

    async def run():
        try:
            store = await asyncio.wait_for(MemoryStore.connect(DSN, 3, schema="aif_pytest"), 5)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"postgres 없음: {e}")
        ident = f"pytest-{os.getpid()}"
        try:
            cid = await store.companion_for(ident, "haru")
            assert cid == await store.companion_for(ident, "haru")
            call = await store.start_call(cid, "room-x")
            f = await store.add(cid, "fact", "고양이를 키운다", [1.0, 0.0, 0.0], call_id=call)
            await store.add(cid, "fact", "커피를 싫어한다", [0.0, 1.0, 0.0])
            due = datetime.now(timezone.utc) + timedelta(days=2)
            await store.add(cid, "event", "면접", [0.0, 0.0, 1.0], due_at=due)
            assert {m.content for m in await store.facts(cid)} == {"고양이를 키운다", "커피를 싫어한다"}
            assert [m.content for m in await store.events(cid)] == ["면접"]
            hits = await store.search(cid, [0.9, 0.1, 0.0], k=1, min_sim=0.5)
            assert [m.id for m, _ in hits] == [f]
            assert await store.search(cid, [0.9, 0.1, 0.0], k=3, exclude={f}, min_sim=0.9) == []
            await store.add_utterances(call, [("user", "안녕", datetime.now(timezone.utc))])
            await store.end_call(call, "test")
            assert await store.call_count(cid) == 1
        finally:
            assert await store.forget_user(ident)
            await store.close()

    asyncio.run(run())


def test_dimension_mismatch_is_reported():
    from aif_agent.memory.store import MemoryStore

    async def run():
        try:
            store = await asyncio.wait_for(MemoryStore.connect(DSN, 3, schema="aif_pytest"), 5)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"postgres 없음: {e}")
        await store.close()
        with pytest.raises(RuntimeError, match="차원"):
            await MemoryStore.connect(DSN, 4, schema="aif_pytest")

    asyncio.run(run())
