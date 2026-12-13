"""기억 저장소 (postgres + pgvector).

DESIGN.md 데이터 모델의 users, companions, calls, utterances, memories를 다룬다.
통화 원음은 저장하지 않는다. utterances에는 텍스트(와 나중에 운율 특징)만 남는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import asyncpg

MemoryType = str  # "fact" | "episode" | "event"


def schema_sql(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS users (
    id bigserial PRIMARY KEY,
    identity text UNIQUE NOT NULL,          -- LiveKit 참가자 identity (앱 계정 연결 전 임시 식별자)
    display_name text,
    call_window text,                        -- 선발신 허용 시간대
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS companions (
    id bigserial PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    persona text NOT NULL,
    nickname text,
    honorific text,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, persona)
);
CREATE TABLE IF NOT EXISTS calls (
    id bigserial PRIMARY KEY,
    companion_id bigint NOT NULL REFERENCES companions(id) ON DELETE CASCADE,
    room text,
    direction text NOT NULL DEFAULT 'in',    -- in | out
    channel text NOT NULL DEFAULT 'app',     -- app | pstn
    started_at timestamptz NOT NULL DEFAULT now(),
    ended_at timestamptz,
    end_reason text
);
CREATE TABLE IF NOT EXISTS utterances (
    id bigserial PRIMARY KEY,
    call_id bigint NOT NULL REFERENCES calls(id) ON DELETE CASCADE,
    speaker text NOT NULL,                   -- user | assistant
    text text NOT NULL,
    prosody_json jsonb,
    emotion text,
    ts timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS memories (
    id bigserial PRIMARY KEY,
    companion_id bigint NOT NULL REFERENCES companions(id) ON DELETE CASCADE,
    type text NOT NULL CHECK (type IN ('fact', 'episode', 'event')),
    content text NOT NULL,
    embedding vector({dim}),
    salience real NOT NULL DEFAULT 0.5,
    due_at timestamptz,                      -- event: 일정 시각 (선발신 후속 전화 기준)
    status text NOT NULL DEFAULT 'active',   -- active | done | cancelled | archived
    source_call_id bigint REFERENCES calls(id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS memories_companion_idx ON memories (companion_id, type, status);
"""


@dataclass
class Memory:
    id: int
    type: MemoryType
    content: str
    salience: float
    due_at: datetime | None
    status: str
    created_at: datetime


def _vec(v: list[float] | None) -> str | None:
    return None if v is None else "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def _row(r: asyncpg.Record) -> Memory:
    return Memory(
        id=r["id"], type=r["type"], content=r["content"], salience=r["salience"],
        due_at=r["due_at"], status=r["status"], created_at=r["created_at"],
    )


_COLS = "id, type, content, salience, due_at, status, created_at"


class MemoryStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool

    @classmethod
    async def connect(cls, dsn: str, dim: int, *, schema: str | None = None) -> MemoryStore:
        """schema를 주면 그 스키마에 테이블을 만든다 (테스트가 실제 테이블을 건드리지 않게)."""
        settings = {"search_path": f"{schema},public"} if schema else None
        if schema:
            con = await asyncpg.connect(dsn)
            try:
                await con.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            finally:
                await con.close()
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4, server_settings=settings)
        try:
            async with pool.acquire() as con:
                # 여러 워커 프로세스가 동시에 스키마를 만들지 않게 잠근다
                async with con.transaction():
                    await con.execute("SELECT pg_advisory_xact_lock(7012026)")
                    await con.execute(schema_sql(dim))
                    have = await con.fetchval(
                        "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'memories'::regclass "
                        "AND attname = 'embedding'"
                    )
            if have != dim:
                raise RuntimeError(
                    f"memories.embedding 차원이 {have}인데 임베딩은 {dim}차원이다. "
                    "AIF_EMBED_DIM을 맞추거나 기존 기억을 옮긴 뒤 테이블을 다시 만들어야 한다."
                )
        except BaseException:
            await pool.close()
            raise
        return cls(pool)

    async def close(self) -> None:
        await self.pool.close()

    # --- 사용자·친구·통화 ---

    async def companion_for(self, identity: str, persona: str) -> int:
        async with self.pool.acquire() as con:
            uid = await con.fetchval(
                "INSERT INTO users (identity) VALUES ($1) "
                "ON CONFLICT (identity) DO UPDATE SET identity = EXCLUDED.identity RETURNING id",
                identity,
            )
            return await con.fetchval(
                "INSERT INTO companions (user_id, persona) VALUES ($1, $2) "
                "ON CONFLICT (user_id, persona) DO UPDATE SET persona = EXCLUDED.persona RETURNING id",
                uid, persona,
            )

    async def start_call(
        self, companion_id: int, room: str, direction: str = "in", channel: str = "app"
    ) -> int:
        return await self.pool.fetchval(
            "INSERT INTO calls (companion_id, room, direction, channel)"
            " VALUES ($1, $2, $3, $4) RETURNING id",
            companion_id, room, direction, channel,
        )

    async def end_call(self, call_id: int, reason: str = "") -> None:
        await self.pool.execute(
            "UPDATE calls SET ended_at = now(), end_reason = $2 WHERE id = $1", call_id, reason
        )

    async def add_utterances(self, call_id: int, rows: list[tuple[str, str, datetime]]) -> None:
        if rows:
            await self.pool.executemany(
                "INSERT INTO utterances (call_id, speaker, text, ts) VALUES ($1, $2, $3, $4)",
                [(call_id, s, t, ts) for s, t, ts in rows],
            )

    async def call_count(self, companion_id: int) -> int:
        return await self.pool.fetchval(
            "SELECT count(*) FROM calls WHERE companion_id = $1 AND ended_at IS NOT NULL", companion_id
        )

    # --- 기억 읽기 ---

    async def facts(self, companion_id: int) -> list[Memory]:
        rows = await self.pool.fetch(
            f"SELECT {_COLS} FROM memories WHERE companion_id = $1 AND type = 'fact' "
            "AND status = 'active' ORDER BY salience DESC, updated_at DESC LIMIT 60",
            companion_id,
        )
        return [_row(r) for r in rows]

    async def episodes(self, companion_id: int, n: int = 3) -> list[Memory]:
        rows = await self.pool.fetch(
            f"SELECT {_COLS} FROM memories WHERE companion_id = $1 AND type = 'episode' "
            "AND status = 'active' ORDER BY created_at DESC LIMIT $2",
            companion_id, n,
        )
        return [_row(r) for r in rows]

    async def events(
        self, companion_id: int, *, past: timedelta = timedelta(days=7), ahead: timedelta = timedelta(days=60)
    ) -> list[Memory]:
        """아직 끝나지 않은 일정. 최근에 지난 일정도 포함한다("면접 어땠어?" 후속용)."""
        now = datetime.now(timezone.utc)
        rows = await self.pool.fetch(
            f"SELECT {_COLS} FROM memories WHERE companion_id = $1 AND type = 'event' "
            "AND status = 'active' AND (due_at IS NULL OR due_at BETWEEN $2 AND $3) "
            "ORDER BY due_at NULLS LAST LIMIT 20",
            companion_id, now - past, now + ahead,
        )
        return [_row(r) for r in rows]

    async def search(
        self, companion_id: int, embedding: list[float], *, k: int = 3, min_sim: float = 0.3,
        exclude: set[int] | None = None,
    ) -> list[tuple[Memory, float]]:
        rows = await self.pool.fetch(
            f"SELECT {_COLS}, 1 - (embedding <=> $2::vector) AS sim FROM memories "
            "WHERE companion_id = $1 AND status = 'active' AND embedding IS NOT NULL "
            "AND NOT (id = ANY($3::bigint[])) ORDER BY embedding <=> $2::vector LIMIT $4",
            companion_id, _vec(embedding), list(exclude or ()), k,
        )
        return [(_row(r), r["sim"]) for r in rows if r["sim"] >= min_sim]

    async def owned_ids(self, companion_id: int, ids: list[int]) -> set[int]:
        rows = await self.pool.fetch(
            "SELECT id FROM memories WHERE companion_id = $1 AND id = ANY($2::bigint[])",
            companion_id, ids,
        )
        return {r["id"] for r in rows}

    # --- 기억 쓰기 ---

    async def add(
        self, companion_id: int, type: MemoryType, content: str, embedding: list[float] | None, *,
        salience: float = 0.5, due_at: datetime | None = None, call_id: int | None = None,
    ) -> int:
        return await self.pool.fetchval(
            "INSERT INTO memories (companion_id, type, content, embedding, salience, due_at, source_call_id) "
            "VALUES ($1, $2, $3, $4::vector, $5, $6, $7) RETURNING id",
            companion_id, type, content, _vec(embedding), salience, due_at, call_id,
        )

    async def update(
        self, memory_id: int, *, content: str | None = None, embedding: list[float] | None = None,
        due_at: datetime | None = None, status: str | None = None,
    ) -> None:
        await self.pool.execute(
            "UPDATE memories SET content = COALESCE($2, content), "
            "embedding = COALESCE($3::vector, embedding), due_at = COALESCE($4, due_at), "
            "status = COALESCE($5, status), updated_at = now() WHERE id = $1",
            memory_id, content, _vec(embedding), due_at, status,
        )

    # --- 사용자 관리 (기억 열람·삭제) ---

    async def list_for_identity(self, identity: str) -> list[tuple[str, Memory]]:
        rows = await self.pool.fetch(
            f"SELECT c.persona, m.{_COLS.replace(', ', ', m.')} FROM memories m "
            "JOIN companions c ON c.id = m.companion_id JOIN users u ON u.id = c.user_id "
            "WHERE u.identity = $1 AND m.status <> 'archived' ORDER BY m.type, m.created_at",
            identity,
        )
        return [(r["persona"], _row(r)) for r in rows]

    async def delete_memory(self, memory_id: int) -> bool:
        return (await self.pool.execute("DELETE FROM memories WHERE id = $1", memory_id)) != "DELETE 0"

    async def forget_user(self, identity: str) -> bool:
        """사용자와 그 친구·통화·발화·기억을 모두 지운다 (CASCADE)."""
        return (await self.pool.execute("DELETE FROM users WHERE identity = $1", identity)) != "DELETE 0"
