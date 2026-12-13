import asyncio
from types import SimpleNamespace

from livekit import rtc

from aif_agent import phone

SIP = rtc.ParticipantKind.PARTICIPANT_KIND_SIP
STD = rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD


def p(kind, identity="u1", attrs=None, sid="PA_1"):
    return SimpleNamespace(kind=kind, identity=identity, attributes=attrs or {}, sid=sid)


def test_normalize_number():
    assert phone.normalize_number("010-1234-5678") == "+821012345678"
    assert phone.normalize_number("+82 10 1234 5678") == "+821012345678"
    assert phone.normalize_number("tel:+12025550123") == "+12025550123"
    assert phone.normalize_number("0082-10-1234-5678") == "+821012345678"
    assert phone.normalize_number("hello") is None
    assert phone.normalize_number("") is None


def test_mask_number():
    assert phone.mask_number("+821012345678") == "+82****5678"
    assert "1234" not in phone.mask_number("+821012345678")


def test_allowed_numbers(monkeypatch):
    monkeypatch.setenv("AIF_ALLOWED_NUMBERS", "010-1234-5678, bogus ,+12025550123")
    assert phone.allowed_numbers() == {"+821012345678", "+12025550123"}
    monkeypatch.delenv("AIF_ALLOWED_NUMBERS")
    assert phone.allowed_numbers() == set()


def test_identify_app_and_sip():
    assert phone.identify(p(STD, "jihoon"), "") == phone.Caller("jihoon", "app", "in")
    c = phone.identify(p(SIP, "sip_x", {"sip.phoneNumber": "+821012345678"}), "")
    assert c == phone.Caller("tel:+821012345678", "pstn", "in")
    out = phone.identify(p(SIP, "tel:+821012345678"), '{"direction": "out"}')
    assert out == phone.Caller("tel:+821012345678", "pstn", "out")
    anon = phone.identify(p(SIP, "sip_anon", {"sip.phoneNumber": "anonymous"}, sid="PA_9"), "")
    assert anon.identity == "sip-anon:PA_9"


def test_call_direction():
    assert phone.call_direction("") == "in"
    assert phone.call_direction("not json") == "in"
    assert phone.call_direction('{"direction": "out"}') == "out"
    assert phone.call_direction('["out"]') == "in"


def test_wait_answered_app_is_immediate():
    assert asyncio.run(phone.wait_answered(None, p(STD)))
    assert asyncio.run(phone.wait_answered(None, p(SIP, attrs={"sip.callStatus": "active"})))
