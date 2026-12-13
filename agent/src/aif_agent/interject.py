"""통화 중 맞장구와 끼어들기.

사람은 상대가 말하는 도중에도 "응", "어어" 하고 맞장구치고, 가끔은 말을 자르고 들어온다.
사용자가 잠깐 멈출 때마다(VAD 발화 끝) 아래 둘 중 하나를 할지 정한다.

- ack: 미리 합성해 캐시한 짧은 맞장구를 바로 재생한다. TTS를 기다리지 않으므로 지연이 거의 없다.
  멈춤이 문장 사이였으면 중간 맞장구가 되고, 실제 턴 끝이었으면 LLM 응답 앞의 쿠션어가 된다.
  (LiveKit은 응답 음성을 맞장구 뒤에 이어 재생하고, LLM 생성은 그동안 병렬로 진행된다.)
- cutin: 사용자가 충분히 길게 말한 뒤 멈추면, 지금까지 들은 내용에 짧게 끼어든다.
  곧바로 턴 종료가 판정되면 정상 응답이 같은 내용을 다루므로 끼어들기는 취소한다.

확률·쿨다운·기준 시간은 전부 환경변수로 조정한다. AIF_INTERJECT=0이면 끈다.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from livekit import rtc

logger = logging.getLogger("aif.interject")

FILLERS_PATH = Path(__file__).resolve().parents[2] / "personas" / "fillers.json"

Decision = Literal["ack", "cutin"] | None

CUTIN_INSTRUCTIONS = """\
상대가 아직 말하는 중인데, 친한 친구처럼 자연스럽게 말을 끊고 짧게 끼어든다.
지금까지 상대가 한 말: "{heard}"
반응, 놀람, 짧은 되물음 중 하나로 한 문장만 말한다. 길게 설명하거나 화제를 바꾸지 않는다."""


def _float_env(key: str, default: float) -> float:
    value = os.getenv(key)
    return float(value) if value else default


@dataclass
class InterjectConfig:
    enabled: bool = True
    pause_delay: float = 0.10  # VAD 발화 끝 뒤 이만큼 기다렸다가 판단 (바로 다시 말하면 생략)
    ack_min_speech: float = 0.6  # 이번 턴 누적 발화가 이보다 짧으면 맞장구 안 함 (잡음·한 단어)
    ack_prob: float = 0.5
    cutin_min_speech: float = 6.0  # 이만큼 길게 말한 뒤에만 끼어들기 후보
    cutin_prob: float = 0.25
    cooldown: float = 3.0  # 맞장구·끼어들기 사이 최소 간격

    @classmethod
    def from_env(cls) -> InterjectConfig:
        d = cls()
        return cls(
            enabled=os.getenv("AIF_INTERJECT", "1") not in ("0", "false", "off"),
            pause_delay=_float_env("AIF_INTERJECT_PAUSE_DELAY", d.pause_delay),
            ack_min_speech=_float_env("AIF_ACK_MIN_SPEECH", d.ack_min_speech),
            ack_prob=_float_env("AIF_ACK_PROB", d.ack_prob),
            cutin_min_speech=_float_env("AIF_CUTIN_MIN_SPEECH", d.cutin_min_speech),
            cutin_prob=_float_env("AIF_CUTIN_PROB", d.cutin_prob),
            cooldown=_float_env("AIF_INTERJECT_COOLDOWN", d.cooldown),
        )


def decide(
    cfg: InterjectConfig,
    *,
    turn_speech: float,
    since_last: float,
    heard: str,
    roll: Callable[[], float] = random.random,
) -> Decision:
    """멈춤 한 번에 대해 무엇을 할지 정한다. 상태 없는 순수 함수라 테스트하기 쉽다."""
    if not cfg.enabled or since_last < cfg.cooldown:
        return None
    if turn_speech >= cfg.cutin_min_speech and heard.strip() and roll() < cfg.cutin_prob:
        return "cutin"
    if turn_speech >= cfg.ack_min_speech and roll() < cfg.ack_prob:
        return "ack"
    return None


def load_fillers(speech_level: str, kind: str = "ack") -> list[str]:
    data = json.loads(FILLERS_PATH.read_text(encoding="utf-8"))
    return list(data[speech_level][kind])


class ClipBank:
    """맞장구 음성을 TTS로 한 번 합성해 메모리·디스크에 캐시한다. (합성 음성만, 통화 원음 아님)"""

    def __init__(
        self, tts, texts: list[str], cache_dir: Path, voice_key: str, max_ms: int = 900
    ) -> None:
        self._tts = tts
        self._max_ms = max_ms
        self._texts = texts
        self._dir = cache_dir
        self._voice_key = voice_key
        self._clips: dict[str, list[rtc.AudioFrame]] = {}

    @property
    def ready(self) -> bool:
        return bool(self._clips)


    def _path(self, text: str) -> Path:
        h = hashlib.sha1(f"{self._voice_key}|{text}".encode()).hexdigest()[:16]
        return self._dir / f"{h}.pcm"

    async def load(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        for text in self._texts:
            try:
                if frames := await self._load_one(text):
                    self._clips[text] = frames
            except Exception:
                logger.exception("맞장구 음성 합성 실패: %s", text)

    async def _load_one(self, text: str) -> list[rtc.AudioFrame]:
        sr, ch = self._tts.sample_rate, self._tts.num_channels
        path = self._path(text)
        if path.exists():
            pcm = path.read_bytes()
        else:
            async with self._tts.synthesize(text) as stream:
                parts = [ev.frame.data.tobytes() async for ev in stream]
            pcm = b"".join(parts)
            path.write_bytes(pcm)
        pcm = trim_clip(pcm, sr, ch, max_ms=self._max_ms)
        step = sr // 100 * ch * 2  # 10ms 프레임
        return [
            rtc.AudioFrame(pcm[i : i + step], sr, ch, len(pcm[i : i + step]) // (2 * ch))
            for i in range(0, len(pcm), step)
            if len(pcm[i : i + step]) >= 2 * ch
        ]

    def pick(self) -> tuple[str, list[rtc.AudioFrame]] | None:
        if not self._clips:
            return None
        text = random.choice(list(self._clips))
        return text, self._clips[text]


def trim_clip(pcm: bytes, sr: int, ch: int, *, max_ms: int, threshold: float = 300.0) -> bytes:
    """TTS가 붙이는 앞뒤 무음을 잘라낸다. 앞 무음이 그대로 지연이 되기 때문이다.

    너무 긴 맞장구("음……")는 max_ms에서 자르고 끝을 50ms 페이드아웃한다.
    """
    a = np.frombuffer(pcm, dtype=np.int16).reshape(-1, ch)
    win = sr // 100  # 10ms
    n = len(a) // win
    if n == 0:
        return pcm
    rms = np.sqrt((a[: n * win].astype(np.float32) ** 2).reshape(n, -1).mean(axis=1))
    voiced = np.flatnonzero(rms > threshold)
    if voiced.size == 0:
        return b""
    start = max(0, (voiced[0] - 3) * win)  # 30ms 여유
    end = min(len(a), (voiced[-1] + 8) * win)  # 80ms 여유
    end = min(end, start + sr * max_ms // 1000)
    out = a[start:end].astype(np.float32)
    fade = min(len(out), sr // 20)
    out[len(out) - fade :] *= np.linspace(1.0, 0.0, fade)[:, None]
    return out.astype(np.int16).tobytes()


def needs_reply(items, user_item, own_items=()) -> bool:
    """끼어들기 뒤 user_item에 아직 아무도 답하지 않았는지.

    끼어들기 자신의 응답은 재생이 끝날 때 기록되므로 user_item보다 뒤에 붙는다. 그것은 답으로 치지 않는다.
    """
    ids = [getattr(it, "id", None) for it in items]
    uid = getattr(user_item, "id", None)
    if uid not in ids:
        return False
    own = {getattr(it, "id", None) for it in own_items}
    after = items[ids.index(uid) + 1 :]
    return not any(
        getattr(it, "role", None) == "user"
        or (getattr(it, "role", None) == "assistant" and getattr(it, "id", None) not in own)
        for it in after
    )


async def _frames(frames: list[rtc.AudioFrame]) -> AsyncIterator[rtc.AudioFrame]:
    for f in frames:
        yield f


class Interjector:
    """AgentSession 이벤트를 보고 맞장구·끼어들기를 낸다."""

    def __init__(self, session, clips: ClipBank, cfg: InterjectConfig, on_event=None) -> None:
        self._s = session
        self._clips = clips
        self._cfg = cfg
        self._on_event = on_event or (lambda kind, turn_speech: None)
        self._speech_started: float | None = None
        self._turn_speech = 0.0
        self._heard: list[str] = []
        self._last = 0.0
        self._pending: asyncio.Task | None = None
        self._cutin_handle = None
        self._tasks: set[asyncio.Task] = set()

    def attach(self) -> None:
        self._s.on("user_state_changed", self._on_user_state)
        self._s.on("user_input_transcribed", self._on_transcript)
        self._s.on("conversation_item_added", self._on_item)

    def _on_user_state(self, ev) -> None:
        now = time.monotonic()
        if ev.new_state == "speaking":
            self._speech_started = now
            if self._pending:
                self._pending.cancel()  # 다시 말하기 시작하면 판단 취소
        elif ev.old_state == "speaking" and self._speech_started is not None:
            self._turn_speech += now - self._speech_started
            self._speech_started = None
            self._pending = asyncio.create_task(self._after_pause())

    def _on_transcript(self, ev) -> None:
        if ev.is_final and ev.transcript.strip():
            self._heard.append(ev.transcript.strip())

    def _on_item(self, ev) -> None:
        if getattr(ev.item, "role", None) != "user":
            return
        # 사용자 턴이 확정됐다. 끼어들기가 아직 재생 중이면 LiveKit은 끊을 수 없는 발화라며
        # 정상 응답을 건너뛴다. 끼어들기가 끝난 뒤 응답이 없으면 다시 요청한다.
        if self._cutin_handle is not None and not self._cutin_handle.done():
            task = asyncio.create_task(self._reply_after(self._cutin_handle, ev.item))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        self._cutin_handle = None
        self._turn_speech = 0.0
        self._heard.clear()

    async def _reply_after(self, handle, user_item) -> None:
        await handle
        await asyncio.sleep(0.3)
        if needs_reply(self._s.history.items, user_item, handle.chat_items) and self._s.agent_state not in (
            "thinking",
            "speaking",
        ):
            logger.info("reply after cutin")
            self._s.generate_reply()

    async def _after_pause(self) -> None:
        await asyncio.sleep(self._cfg.pause_delay)
        if self._speech_started is not None or self._s.agent_state == "speaking":
            return
        now = time.monotonic()
        choice = decide(
            self._cfg,
            turn_speech=self._turn_speech,
            since_last=now - self._last,
            heard=" ".join(self._heard),
        )
        if choice == "ack":
            picked = self._clips.pick()
            if picked is None:
                return
            text, frames = picked
            # 끊을 수 있게 둔다. 끊을 수 없는 발화 중에 턴이 끝나면 LiveKit이 정상 응답을 건너뛴다.
            self._s.say(text, audio=_frames(frames), allow_interruptions=True, add_to_chat_ctx=False)
        elif choice == "cutin":
            heard = " ".join(self._heard)[-300:]
            self._cutin_handle = self._s.generate_reply(
                instructions=CUTIN_INSTRUCTIONS.format(heard=heard), allow_interruptions=False
            )
        else:
            return
        self._last = now
        logger.info("interject %s (turn_speech=%.1fs)", choice, self._turn_speech)
        self._on_event(choice, self._turn_speech)
