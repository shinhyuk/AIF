"""통화가 끝난 뒤 대화 텍스트에서 기억을 뽑는다.

LLM에 기존 사실·일정(id 포함)과 이번 통화 대화를 주고, 추가·수정·정리할 항목을 구조화된 JSON으로 받는다.
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, time
from typing import Literal
from zoneinfo import ZoneInfo

import anthropic
from pydantic import BaseModel, Field

from aif_agent.memory.store import Memory

logger = logging.getLogger("aif.memory")


class FactOp(BaseModel):
    op: Literal["add", "update", "remove"]
    id: int | None = Field(description="update/remove일 때 기존 사실의 id. add면 null")
    content: str = Field(description="사실 한 문장. remove면 빈 문자열")


class EventOp(BaseModel):
    op: Literal["add", "update", "done", "cancel"]
    id: int | None = Field(description="update/done/cancel일 때 기존 일정 id. add면 null")
    content: str = Field(description="일정 내용 한 문장 (예: '회사 최종 면접')")
    due_at: str | None = Field(description="일정 날짜나 시각, ISO 8601 (YYYY-MM-DD 또는 YYYY-MM-DDTHH:MM). 모르면 null")


class Extraction(BaseModel):
    summary: str = Field(description="이번 통화 요약 2~3문장. 사용자가 무슨 이야기를 했는지 중심")
    mood: str = Field(description="사용자 감정 흐름을 짧게 (예: '피곤했다가 웃으며 마무리')")
    salience: float = Field(description="이 통화가 얼마나 중요한지 0~1")
    facts: list[FactOp]
    events: list[EventOp]


SYSTEM = """\
너는 AI 친구의 기억 담당이다. 친구와 사용자의 전화 대화를 읽고, 친한 친구라면 다음에 기억하고 있을 것을 정리한다.

사실(facts): 사용자에 대해 오래 유효한 것. 이름·호칭, 가족·친구·반려동물 이름, 직업·학교, 사는 곳, 취향, 습관, 고민, 건강 같은 근황.
- 사용자에 대한 것만. AI 친구 자신에 대한 내용은 넣지 않는다.
- 한 항목에 한 가지 사실, 짧은 문장으로. 예: "여동생 이름은 민지다", "회사까지 왕복 세 시간 걸린다"
- 기존 사실과 같은 내용이면 넣지 않는다. 바뀌었으면 update, 틀렸다고 밝혀졌으면 remove.
- 대화에서 확실히 나온 것만. 추측하지 않는다.

일정(events): 앞으로 있을 일이나 결과가 궁금한 일. 예: 면접, 시험, 여행, 병원, 친구 결혼식.
- 상대적 날짜("다음 주 화요일", "모레")는 통화 시각 기준으로 실제 날짜로 바꾼다. 날짜를 알 수 없으면 null.
- 이미 일어났다고 말한 기존 일정은 done, 취소됐으면 cancel.

요약(summary): 이번 통화에서 사용자가 한 이야기 중심으로 2~3문장. 다음 통화에서 "지난번에 ~했잖아"라고 꺼낼 수 있게.
- 날짜는 "다음 주 화요일" 같은 상대 표현 대신 "12월 15일(화)"처럼 실제 날짜로 쓴다. 요약은 나중에 읽히기 때문이다.
없으면 빈 목록을 준다."""


def _fmt_existing(facts: list[Memory], events: list[Memory]) -> str:
    lines = ["## 기존 사실"]
    lines += [f"- id={m.id}: {m.content}" for m in facts] or ["- (없음)"]
    lines.append("## 기존 일정")
    lines += [
        f"- id={m.id}: {m.content} ({m.due_at.isoformat() if m.due_at else '날짜 모름'})" for m in events
    ] or ["- (없음)"]
    return "\n".join(lines)


def build_request(
    transcript: list[tuple[str, str]], facts: list[Memory], events: list[Memory],
    *, now: datetime, persona_name: str,
) -> str:
    convo = "\n".join(f"{'사용자' if s == 'user' else persona_name}: {t}" for s, t in transcript)
    weekday = "월화수목금토일"[now.weekday()]
    return (
        f"통화 시각: {now:%Y-%m-%d %H:%M} ({weekday}요일, {now.tzinfo})\n\n"
        f"{_fmt_existing(facts, events)}\n\n## 이번 통화\n{convo}"
    )


def parse_due(value: str | None, tz: ZoneInfo) -> datetime | None:
    """'YYYY-MM-DD'면 그날 오전 9시(현지), 시각이 있으면 그대로. 잘못된 값은 None."""
    if not value:
        return None
    try:
        if len(value) <= 10:
            return datetime.combine(date.fromisoformat(value), time(9, 0), tz)
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo else dt.replace(tzinfo=tz)
    except ValueError:
        logger.warning("일정 날짜를 읽지 못함: %r", value)
        return None


class Extractor:
    def __init__(self, model: str | None = None) -> None:
        # Claude Code 원격 세션에서는 ANTHROPIC_API_KEY가 비어 들어와 별도 이름을 먼저 본다
        api_key = os.getenv("AIF_ANTHROPIC_API_KEY") or None
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model or os.getenv("AIF_MEMORY_MODEL") or os.getenv("AIF_LLM_MODEL") or "claude-haiku-5-5"

    async def extract(self, request: str) -> Extraction | None:
        resp = await self._client.messages.parse(
            model=self._model,
            max_tokens=4000,
            system=SYSTEM,
            messages=[{"role": "user", "content": request}],
            output_format=Extraction,
        )
        if resp.stop_reason == "refusal":
            logger.warning("기억 추출 거절: %s", resp.stop_details)
            return None
        return resp.parsed_output
