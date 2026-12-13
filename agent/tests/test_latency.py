import json

import pytest

from aif_agent.latency import LatencyTracker
from aif_agent.persona import build_instructions
from summarize import percentile, summarize


def test_turn_flushes_only_when_all_segments_arrive(tmp_path):
    log = tmp_path / "lat.jsonl"
    t = LatencyTracker(log, call_id="room-1")
    t.on_llm("s1", 0.25)
    t.on_tts("s1", 0.10)
    assert not log.exists()
    t.on_eou("s1", 0.30, 0.12)
    rec = json.loads(log.read_text().strip())
    assert rec["total"] == pytest.approx(0.65)
    assert rec["call_id"] == "room-1"


def test_only_first_llm_and_tts_count(tmp_path):
    log = tmp_path / "lat.jsonl"
    t = LatencyTracker(log)
    t.on_eou("s1", 0.3, 0.1)
    t.on_llm("s1", 0.2)
    t.on_llm("s1", 9.0)  # 무시돼야 함 (아직 flush 전 두 번째 호출)
    t.on_tts("s1", 0.1)
    rec = json.loads(log.read_text().strip())
    assert rec["llm_ttft"] == 0.2


def test_summarize_percentiles():
    recs = [{"eou_delay": 0.3, "llm_ttft": 0.2, "tts_ttfb": 0.1, "total": x / 10} for x in range(1, 11)]
    s = summarize(recs)
    assert s["total"]["n"] == 10
    assert s["total"]["p50"] == pytest.approx(0.55)
    assert percentile([1.0], 95) == 1.0


def test_instructions_include_ai_disclosure_rule():
    text = build_instructions("haru", "jondaetmal")
    assert "너는 AI다" in text
    assert "존댓말" in text
    with pytest.raises(ValueError):
        build_instructions("haru", "unknown")


def test_interject_records_do_not_count_as_turns(tmp_path):
    log = tmp_path / "lat.jsonl"
    t = LatencyTracker(log)
    t.on_interject("ack", 2.0)
    t.on_eou("s1", 0.3, 0.1)
    t.on_llm("s1", 0.2)
    t.on_tts("s1", 0.1)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r.get("type", "turn") for r in rows] == ["interject", "turn"]
    turns = [r for r in rows if r.get("type", "turn") == "turn"]
    assert summarize(turns)["total"]["n"] == 1


def test_negative_metrics_from_prerecorded_audio_are_ignored(tmp_path):
    log = tmp_path / "lat.jsonl"
    t = LatencyTracker(log)
    t.on_eou("s1", 0.3, 0.1)
    t.on_llm("s1", 0.2)
    t.on_tts("s1", -1.0)  # 맞장구 재생
    assert not log.exists()
    t.on_tts("s1", 0.1)
    assert json.loads(log.read_text())["tts_ttfb"] == 0.1


def test_reply_record_is_separate_from_turns(tmp_path):
    import json

    from aif_agent.latency import LatencyTracker

    log = tmp_path / "l.jsonl"
    LatencyTracker(log).on_reply(0.8)
    rec = json.loads(log.read_text())
    assert rec["type"] == "reply" and rec["e2e"] == 0.8
