from aif_agent.interject import InterjectConfig, decide, load_fillers

CFG = InterjectConfig(ack_prob=0.5, cutin_prob=0.25, ack_min_speech=0.6, cutin_min_speech=6.0, cooldown=3.0)


def always(x):
    return lambda: x


def test_no_interject_within_cooldown():
    assert decide(CFG, turn_speech=10, since_last=1.0, heard="어제 있잖아", roll=always(0.0)) is None


def test_short_noise_gets_nothing():
    assert decide(CFG, turn_speech=0.3, since_last=99, heard="", roll=always(0.0)) is None


def test_ack_after_some_speech():
    assert decide(CFG, turn_speech=1.5, since_last=99, heard="응", roll=always(0.1)) == "ack"
    assert decide(CFG, turn_speech=1.5, since_last=99, heard="응", roll=always(0.9)) is None


def test_cutin_needs_long_speech_and_text():
    assert decide(CFG, turn_speech=7.0, since_last=99, heard="오늘 회사에서", roll=always(0.1)) == "cutin"
    # 들은 내용이 없으면 끼어들 수 없으니 맞장구로
    assert decide(CFG, turn_speech=7.0, since_last=99, heard=" ", roll=always(0.1)) == "ack"
    assert decide(CFG, turn_speech=3.0, since_last=99, heard="오늘", roll=always(0.1)) == "ack"


def test_disabled():
    off = InterjectConfig(enabled=False)
    assert decide(off, turn_speech=10, since_last=99, heard="x", roll=always(0.0)) is None


def test_fillers_exist_for_every_speech_level():
    for level in ("banmal", "jondaetmal"):
        assert load_fillers(level)


def test_trim_clip_removes_leading_silence_and_caps_length():
    import numpy as np

    from aif_agent.interject import trim_clip

    sr = 24000
    silence = np.zeros(sr, dtype=np.int16)  # 1초 무음
    tone = (np.sin(np.arange(sr * 2) / 5) * 8000).astype(np.int16)  # 2초 소리
    out = np.frombuffer(trim_clip(np.concatenate([silence, tone, silence]).tobytes(), sr, 1, max_ms=900), np.int16)
    assert len(out) <= sr * 0.9
    assert abs(out[: sr * 4 // 100]).max() > 1000  # 앞 무음은 30ms 여유만 남는다
    assert trim_clip(silence.tobytes(), sr, 1, max_ms=900) == b""


def test_needs_reply_ignores_cutin_own_message():
    from types import SimpleNamespace as NS

    from aif_agent.interject import needs_reply

    user = NS(id="u1", role="user")
    cutin = NS(id="a1", role="assistant")
    reply = NS(id="a2", role="assistant")
    assert needs_reply([user, cutin], user, [cutin])
    assert not needs_reply([user, cutin, reply], user, [cutin])
    assert not needs_reply([user, cutin, NS(id="u2", role="user")], user, [cutin])
    assert not needs_reply([cutin], user, [cutin])
