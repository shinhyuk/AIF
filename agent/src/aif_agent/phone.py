"""전화번호(SIP) 통화: 발신자 식별, 발신 방향, 받을 때까지 기다리기.

설계 원칙: 임의 번호로는 걸지 않는다. 발신은 AIF_ALLOWED_NUMBERS에 등록된
본인 번호로만 하고(scripts/call.py), 에이전트에는 번호를 거는 도구가 없다.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass

from livekit import rtc

# 국내 010 번호는 +82로 바꾼다. 그 밖에는 + 로 시작하는 E.164만 받는다.
_E164 = re.compile(r"^\+[1-9]\d{7,14}$")


def normalize_number(raw: str) -> str | None:
    s = re.sub(r"[\s\-().]", "", raw or "")
    if s.startswith("tel:"):
        s = s[4:]
    if s.startswith("0") and not s.startswith("00"):
        s = "+82" + s[1:]
    elif s.startswith("00"):
        s = "+" + s[2:]
    return s if _E164.match(s) else None


def mask_number(num: str) -> str:
    """로그용: 끝 4자리만 남긴다."""
    return f"{num[:3]}****{num[-4:]}" if len(num) > 7 else "****"


def allowed_numbers() -> set[str]:
    raw = os.getenv("AIF_ALLOWED_NUMBERS", "")
    return {n for part in raw.split(",") if (n := normalize_number(part))}


def phone_identity(number: str) -> str:
    """전화 사용자를 기억 DB에서 찾는 키. 앱 identity와 섞이지 않게 접두어를 붙인다."""
    return f"tel:{number}"


@dataclass
class Caller:
    identity: str  # 기억 DB 키
    channel: str  # app | pstn
    direction: str  # in | out


def is_sip(p: rtc.RemoteParticipant) -> bool:
    return p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP


def call_direction(room_metadata: str) -> str:
    """scripts/call.py가 방을 만들 때 metadata에 direction=out을 넣는다."""
    try:
        meta = json.loads(room_metadata or "{}")
    except json.JSONDecodeError:
        return "in"
    return "out" if isinstance(meta, dict) and meta.get("direction") == "out" else "in"


def identify(p: rtc.RemoteParticipant, room_metadata: str) -> Caller:
    direction = call_direction(room_metadata)
    if not is_sip(p):
        return Caller(p.identity, "app", direction)
    num = normalize_number(p.attributes.get("sip.phoneNumber", "")) or normalize_number(
        p.identity
    )
    # 번호를 숨긴 발신자는 통화마다 새 사람으로 본다 (기억이 섞이지 않게)
    ident = phone_identity(num) if num else f"sip-anon:{p.sid}"
    return Caller(ident, "pstn", direction)


async def wait_answered(room: rtc.Room, p: rtc.RemoteParticipant, timeout: float = 60) -> bool:
    """AI가 건 전화를 상대가 받을 때까지 기다린다. 앱 통화나 걸려 온 전화는 바로 True."""
    if not is_sip(p) or p.attributes.get("sip.callStatus", "active") == "active":
        return True
    answered = asyncio.Event()

    def _on_attrs(changed: dict, who: rtc.Participant) -> None:
        if who.identity == p.identity and who.attributes.get("sip.callStatus") == "active":
            answered.set()

    room.on("participant_attributes_changed", _on_attrs)
    try:
        await asyncio.wait_for(answered.wait(), timeout)
        return True
    except asyncio.TimeoutError:
        return False
    finally:
        room.off("participant_attributes_changed", _on_attrs)
