"""턴 단위 지연 측정.

LiveKit Agents의 metrics 이벤트는 구간별로 따로 들어온다. speech_id로 묶어
한 턴(사용자 발화 종료 → AI 첫 음성)의 지연을 계산하고 JSONL로 남긴다.

체감 지연 = 턴 종료 판정(end_of_utterance_delay) + LLM 첫 토큰(ttft) + TTS 첫 오디오(ttfb)
end_of_utterance_delay 안에 STT 확정 지연(transcription_delay)이 포함된다.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TurnLatency:
    speech_id: str
    eou_delay: float | None = None  # 발화 끝 → 턴 종료 판정
    stt_delay: float | None = None  # 발화 끝 → STT 확정 결과
    llm_ttft: float | None = None
    tts_ttfb: float | None = None
    ts: float = field(default_factory=time.time)

    @property
    def complete(self) -> bool:
        return None not in (self.eou_delay, self.llm_ttft, self.tts_ttfb)

    @property
    def total(self) -> float | None:
        if not self.complete:
            return None
        return self.eou_delay + self.llm_ttft + self.tts_ttfb  # type: ignore[operator]

    def to_record(self) -> dict:
        rec = asdict(self)
        rec["total"] = self.total
        return rec


class LatencyTracker:
    """speech_id별로 구간 지연을 모으고, 세 구간이 다 차면 파일에 한 줄 쓴다."""

    def __init__(self, log_path: str | Path, call_id: str = "") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.call_id = call_id
        self._turns: dict[str, TurnLatency] = {}

    def _turn(self, speech_id: str) -> TurnLatency:
        return self._turns.setdefault(speech_id, TurnLatency(speech_id))

    def on_eou(self, speech_id: str, eou_delay: float, stt_delay: float) -> None:
        t = self._turn(speech_id)
        t.eou_delay, t.stt_delay = eou_delay, stt_delay
        self._maybe_flush(t)

    def on_llm(self, speech_id: str, ttft: float) -> None:
        if ttft < 0:  # 생성이 없었던 발화 (미리 만든 음성 재생 등)
            return
        t = self._turn(speech_id)
        if t.llm_ttft is None:  # 한 턴에 LLM 호출이 여럿이면 첫 호출만
            t.llm_ttft = ttft
        self._maybe_flush(t)

    def on_tts(self, speech_id: str, ttfb: float) -> None:
        if ttfb < 0:  # 합성 없이 재생한 맞장구 음성은 -1로 들어온다
            return
        t = self._turn(speech_id)
        if t.tts_ttfb is None:  # 첫 문장 합성만 체감 지연에 해당
            t.tts_ttfb = ttfb
        self._maybe_flush(t)

    def on_interject(self, kind: str, turn_speech: float) -> None:
        """맞장구·끼어들기 발생 기록. 턴 지연(total) 계산에는 넣지 않는다."""
        rec = {"type": "interject", "kind": kind, "turn_speech": round(turn_speech, 2),
               "ts": time.time(), "call_id": self.call_id}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def on_reply(self, e2e: float) -> None:
        """LiveKit이 잰 실제 응답 지연(사용자 발화 끝 → 응답 음성 재생 시작).

        total은 구간 합이라 미리 생성·합성한 겹침을 반영하지 못한다. 맞장구는 대화 기록에
        들어가지 않아 여기에 잡히지 않는다.
        """
        rec = {"type": "reply", "e2e": e2e, "ts": time.time(), "call_id": self.call_id}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _maybe_flush(self, t: TurnLatency) -> None:
        if not t.complete:
            return
        rec = t.to_record() | {"call_id": self.call_id}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        del self._turns[t.speech_id]
