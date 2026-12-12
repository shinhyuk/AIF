"""합성 발신자: 마이크 없이 에이전트와 통화해 지연을 잰다.

한국어 테스트 발화를 OpenAI 호환 TTS로 한 번 만들어 캐시하고(logs/sim_utterances/),
LiveKit 방에 사람 참가자로 들어가 차례로 재생한다. 에이전트 쪽 지연 로그(latency.jsonl)와 별개로,
클라이언트가 실제로 느끼는 지연(내 발화 마지막 샘플 → 에이전트 첫 소리)을 sim_calls.jsonl에 남긴다.

사용 (에이전트가 --dev로 떠 있어야 함):
    cd agent && uv run python ../bench/sim_call.py [턴 수]

통화 원음은 저장하지 않는다. 캐시되는 것은 합성한 테스트 발화뿐이다.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from livekit import api, rtc

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

SR = 24000  # OpenAI TTS pcm 출력 = 24kHz s16 mono
FRAME_MS = 10
FRAME = SR * FRAME_MS // 1000

UTTERANCES = [
    "여보세요? 나 방금 퇴근했어.",
    "오늘 회사에서 회의가 너무 길어서 진짜 지쳤어.",
    "점심은 김치찌개 먹었는데 꽤 맛있었어.",
    "주말에 뭐 할지 아직 못 정했어.",
    "요즘 날씨가 갑자기 추워졌더라.",
    "너는 요즘 무슨 생각 해?",
    "아 맞다, 다음 주에 친구 결혼식 가야 돼.",
    "그냥 오늘은 일찍 자고 싶다.",
    "그 영화 봤어? 사람들이 다 재밌다던데.",
    "커피를 너무 많이 마셔서 잠이 안 올 것 같아.",
    "운동을 다시 시작해볼까 고민 중이야.",
    "고마워, 얘기하니까 좀 낫다.",
]

CACHE = ROOT / "logs" / "sim_utterances"
OUT = ROOT / "logs" / "sim_calls.jsonl"

SPEECH_RMS = 300  # 에이전트 음성 시작 판정 (s16 RMS)
AGENT_DONE_SILENCE = 1.2  # 에이전트가 이만큼 조용하면 말이 끝난 것으로 본다
REPLY_TIMEOUT = 15.0


async def synth(text: str, idx: int) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{idx:02d}.pcm"
    if not path.exists():
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=os.getenv("AIF_TTS_BASE_URL") or None)
        resp = await client.audio.speech.create(
            model=os.getenv("AIF_TTS_MODEL") or "gpt-4o-mini-tts",
            voice=os.getenv("AIF_SIM_VOICE") or "nova",  # 에이전트와 다른 목소리
            input=text,
            response_format="pcm",
        )
        path.write_bytes(resp.content)
    return np.frombuffer(path.read_bytes(), dtype=np.int16)


class AgentEar:
    """에이전트 오디오를 듣고 첫 소리·말 끝 시점을 잡는다."""

    def __init__(self) -> None:
        self.last_voice = 0.0
        self.first_voice = 0.0  # voice_event가 set된 순간의 시각
        self.voice_event = asyncio.Event()

    async def listen(self, track: rtc.Track) -> None:
        stream = rtc.AudioStream(track, sample_rate=SR, num_channels=1)
        async for ev in stream:
            pcm = np.frombuffer(ev.frame.data, dtype=np.int16).astype(np.float32)
            if pcm.size and np.sqrt(np.mean(pcm**2)) > SPEECH_RMS:
                self.last_voice = time.perf_counter()
                if not self.voice_event.is_set():
                    self.first_voice = self.last_voice
                    self.voice_event.set()

    async def wait_quiet(self, quiet: float = AGENT_DONE_SILENCE, timeout: float = 30.0) -> None:
        start = time.perf_counter()
        while time.perf_counter() - start < timeout:
            if time.perf_counter() - max(self.last_voice, start) >= quiet:
                return
            await asyncio.sleep(0.05)


async def play(source: rtc.AudioSource, pcm: np.ndarray, tail_silence: float = 0.0) -> float:
    """pcm을 실시간 속도로 보내고, 마지막 음성 샘플을 보낸 시각을 돌려준다."""
    silence = np.zeros(int(SR * tail_silence), dtype=np.int16)
    data = np.concatenate([pcm, silence])
    pad = (-len(data)) % FRAME
    data = np.concatenate([data, np.zeros(pad, dtype=np.int16)])
    speech_end_frame = int(np.ceil(len(pcm) / FRAME))
    t0 = time.perf_counter()
    end_ts = t0
    for i in range(0, len(data), FRAME):
        n = i // FRAME
        frame = rtc.AudioFrame(data[i : i + FRAME].tobytes(), SR, 1, FRAME)
        await source.capture_frame(frame)
        if n + 1 == speech_end_frame:
            end_ts = time.perf_counter()
        # capture_frame은 큐가 찰 때까지 바로 리턴하므로 직접 실시간 속도를 맞춘다
        delay = t0 + (n + 1) * FRAME_MS / 1000 - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
    return end_ts


async def keep_silence(source: rtc.AudioSource, stop: asyncio.Event) -> None:
    """발화 사이에도 무음 프레임을 계속 보내 실제 마이크처럼 동작시킨다."""
    zero = rtc.AudioFrame(bytes(FRAME * 2), SR, 1, FRAME)
    t0 = time.perf_counter()
    n = 0
    while not stop.is_set():
        await source.capture_frame(zero)
        n += 1
        delay = t0 + n * FRAME_MS / 1000 - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)


async def main(turns: int) -> int:
    clips = [await synth(t, i) for i, t in enumerate(UTTERANCES[:turns])]
    room_name = f"sim-{uuid.uuid4().hex[:8]}"
    token = (
        api.AccessToken(os.getenv("LIVEKIT_API_KEY", "devkey"), os.getenv("LIVEKIT_API_SECRET", "secret"))
        .with_identity("sim-caller")
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )
    room = rtc.Room()
    ear = AgentEar()
    listeners: list[asyncio.Task] = []

    @room.on("track_subscribed")
    def _on_track(track: rtc.Track, *_):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            listeners.append(asyncio.create_task(ear.listen(track)))

    await room.connect(os.getenv("LIVEKIT_URL", "ws://localhost:7880"), token)
    source = rtc.AudioSource(SR, 1)
    track = rtc.LocalAudioTrack.create_audio_track("mic", source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    print(f"방 {room_name} 접속, 에이전트 인사 기다리는 중...")

    stop_idle = asyncio.Event()
    idle = asyncio.create_task(keep_silence(source, stop_idle))
    try:
        await asyncio.wait_for(ear.voice_event.wait(), timeout=30)
    except asyncio.TimeoutError:
        print("에이전트가 30초 안에 말하지 않았습니다. 워커가 떠 있는지 확인하세요.")
        return 1
    await ear.wait_quiet()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for i, (text, pcm) in enumerate(zip(UTTERANCES, clips)):
        stop_idle.set()
        await idle
        ear.voice_event.clear()
        end_ts = await play(source, pcm, tail_silence=0.0)
        stop_idle = asyncio.Event()
        idle = asyncio.create_task(keep_silence(source, stop_idle))
        try:
            await asyncio.wait_for(ear.voice_event.wait(), timeout=REPLY_TIMEOUT)
            latency = ear.first_voice - end_ts
        except asyncio.TimeoutError:
            latency = None
        print(f"[{i+1}/{len(clips)}] {text}  → {'무응답' if latency is None else f'{latency*1000:.0f}ms'}")
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"call_id": room_name, "turn": i, "client_latency": latency, "ts": time.time()}) + "\n")
        await ear.wait_quiet()
        await asyncio.sleep(0.5)

    stop_idle.set()
    await idle
    for t in listeners:
        t.cancel()
    await room.disconnect()
    return 0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(UTTERANCES)
    sys.exit(asyncio.run(main(min(n, len(UTTERANCES)))))
