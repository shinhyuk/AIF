"""기억을 시스템 프롬프트 문단으로 만든다."""

from __future__ import annotations

from datetime import datetime

from aif_agent.memory.store import Memory

GUIDE = """\
지난 통화들에서 알게 된 것이다. 친한 친구처럼 자연스럽게 떠올려 쓰되, 기억을 나열하거나
"기억하고 있어"라고 티 내지 않는다. 한 번에 하나만, 대화 흐름에 맞을 때 꺼낸다.
사용자가 틀렸다고 하면 바로 받아들인다."""


def _ago(then: datetime, now: datetime) -> str:
    days = (now.date() - then.astimezone(now.tzinfo).date()).days
    if days <= 0:
        return "오늘"
    if days == 1:
        return "어제"
    if days < 7:
        return f"{days}일 전"
    if days < 30:
        return f"{days // 7}주 전"
    return f"{days // 30}달 전"


def _when(due: datetime, now: datetime) -> str:
    local = due.astimezone(now.tzinfo)
    days = (local.date() - now.date()).days
    weekday = "월화수목금토일"[local.weekday()]
    label = f"{local.month}월 {local.day}일({weekday})"
    if days < 0:
        return f"{label}, {-days}일 지남"
    if days == 0:
        return f"{label}, 오늘"
    if days == 1:
        return f"{label}, 내일"
    return f"{label}, {days}일 뒤"


def format_memory(
    facts: list[Memory], episodes: list[Memory], events: list[Memory], *, now: datetime
) -> str:
    if not (facts or episodes or events):
        return "## 기억\n이 사용자와는 처음 통화한다. 아는 것이 없다."
    parts = ["## 네가 이 사용자에 대해 기억하는 것", GUIDE]
    if facts:
        parts.append("### 사실\n" + "\n".join(f"- {m.content}" for m in facts))
    if episodes:
        parts.append(
            "### 최근 통화\n"
            + "\n".join(f"- {_ago(m.created_at, now)}: {m.content}" for m in episodes)
        )
    if events:
        lines = []
        for m in events:
            when = _when(m.due_at, now) if m.due_at else "날짜 모름"
            lines.append(f"- {m.content} ({when})")
        parts.append(
            "### 일정\n" + "\n".join(lines)
            + "\n지난 일정은 어떻게 됐는지 궁금해해도 좋다. 다가오는 일정은 응원해 준다."
        )
    return "\n\n".join(parts)


def format_recall(hits: list[Memory]) -> str:
    return "방금 말과 관련해 떠오르는 기억 (필요할 때만 자연스럽게):\n" + "\n".join(
        f"- {m.content}" for m in hits
    )
