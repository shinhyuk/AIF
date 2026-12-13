"""합성 발신자: 마이크 없이 에이전트와 통화해 지연을 잰다.

한국어 테스트 발화를 OpenAI 호환 TTS로 한 번 만들어 캐시하고(logs/sim_utterances/),
LiveKit 방에 사람 참가자로 들어가 차례로 재생한다. 에이전트 쪽 지연 로그(latency.jsonl)와 별개로,
클라이언트가 실제로 느끼는 지연(내 발화 마지막 샘플 → 에이전트 첫 소리)을 sim_calls.jsonl에 남긴다.

사용 (에이전트가 --dev로 떠 있어야 함):
    cd agent && uv run python ../bench/sim_call.py [턴 수]

통화 원음은 저장하지 않는다. 캐시되는 것은 합성한 테스트 발화뿐이다.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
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
    # 문장 사이에 멈춤이 있는 긴 발화: 중간 맞장구·끼어들기가 나오는지 본다
    ["오늘 진짜 웃긴 일 있었어.", "회사 엘리베이터에서 팀장님을 만났는데,", "내가 인사를 한다는 게 그만 반말로 해버린 거야.", "팀장님이 잠깐 멈칫하더니 그냥 웃으시더라."],
    ["요즘 이사 갈까 고민 중이야.", "지금 집이 회사랑 너무 멀어서 출퇴근만 왕복 세 시간이거든.", "근데 회사 근처는 월세가 너무 비싸."],
]
PAUSE_BETWEEN = 0.8  # 긴 발화의 문장 사이 멈춤 (VAD 발화 끝이 판정될 만큼)

CACHE = ROOT / "logs" / "sim_utterances"
OUT = ROOT / "logs" / "sim_calls.jsonl"

SPEECH_RMS = 300  # 에이전트 음성 시작 판정 (s16 RMS)
AGENT_DONE_SILENCE = 1.2  # 에이전트가 이만큼 조용하면 말이 끝난 것으로 본다
REPLY_TIMEOUT = 15.0


async def synth_utterance(item: str | list[str], idx: int) -> np.ndarray:
    if isinstance(item, str):
        return await synth(item)
    gap = np.zeros(int(SR * PAUSE_BETWEEN), dtype=np.int16)
    parts = []
    for j, text in enumerate(item):
        if j:
            parts.append(gap)
        parts.append(await synth(text))
    return np.concatenate(parts)


async def synth(text: str) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    voice = os.getenv("AIF_SIM_VOICE") or "nova"
    path = CACHE / f"{hashlib.sha1(f'{voice}|{text}'.encode()).hexdigest()[:16]}.pcm"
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
    return trim_silence(np.frombuffer(path.read_bytes(), dtype=np.int16))


def trim_silence(pcm: np.ndarray, threshold: float = SPEECH_RMS) -> np.ndarray:
    """TTS가 붙인 앞뒤 무음을 잘라 문장 사이 멈춤 길이를 PAUSE_BETWEEN으로 맞춘다."""
    n = len(pcm) // FRAME
    rms = np.sqrt((pcm[: n * FRAME].astype(np.float32) ** 2).reshape(n, FRAME).mean(axis=1))
    voiced = np.flatnonzero(rms > threshold)
    if voiced.size == 0:
        return pcm
    return pcm[voiced[0] * FRAME : (voiced[-1] + 1) * FRAME]


ONSET_GAP = 0.2  # 이만큼 조용하다가 다시 소리가 나면 새 발화 시작으로 본다


class AgentEar:
    """에이전트 오디오를 듣고 발화 시작(onset)·말 끝 시점을 잡는다."""

    def __init__(self) -> None:
        self.last_voice = 0.0
        self.onsets: list[float] = []
        self.voice_event = asyncio.Event()

    async def listen(self, track: rtc.Track) -> None:
        stream = rtc.AudioStream(track, sample_rate=SR, num_channels=1)
        async for ev in stream:
            pcm = np.frombuffer(ev.frame.data, dtype=np.int16).astype(np.float32)
            if pcm.size and np.sqrt(np.mean(pcm**2)) > SPEECH_RMS:
                now = time.perf_counter()
                if now - self.last_voice > ONSET_GAP:
                    self.onsets.append(now)
                self.last_voice = now
                self.voice_event.set()

    async def wait_onset_after(self, t: float, timeout: float) -> float | None:
        """t 이후 처음 시작된 에이전트 발화 시각. 내 발화 도중의 맞장구는 제외된다."""
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            for o in self.onsets:
                if o > t:
                    return o
            await asyncio.sleep(0.01)
        return None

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


async def ear_ready(listeners: list) -> None:
    while not listeners:
        await asyncio.sleep(0.05)


async def main(
    utterances: list, identity: str, outbound: bool = False, speak_first: bool = False
) -> int:
    clips = [await synth_utterance(t, i) for i, t in enumerate(utterances)]
    room_name = f"sim-{uuid.uuid4().hex[:8]}"
    if outbound:
        # scripts/call.py처럼 방을 먼저 만들어 'AI가 건 전화'로 표시한다 (벨 울림 단계는 없음)
        lk = api.LiveKitAPI(os.getenv("LIVEKIT_URL", "ws://localhost:7880").replace("ws", "http", 1))
        await lk.room.create_room(
            api.CreateRoomRequest(name=room_name, metadata=json.dumps({"direction": "out"}))
        )
        await lk.aclose()
    token = (
        api.AccessToken(os.getenv("LIVEKIT_API_KEY", "devkey"), os.getenv("LIVEKIT_API_SECRET", "secret"))
        .with_identity(identity)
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
    if speak_first:
        # 전화를 받은 사람처럼 에이전트 오디오가 붙자마자 "여보세요"부터 한다
        try:
            await asyncio.wait_for(ear_ready(listeners), timeout=30)
        except asyncio.TimeoutError:
            print("에이전트가 30초 안에 들어오지 않았습니다. 워커가 떠 있는지 확인하세요.")
            return 1
        await asyncio.sleep(0.8)
    else:
        try:
            await asyncio.wait_for(ear.voice_event.wait(), timeout=30)
        except asyncio.TimeoutError:
            print("에이전트가 30초 안에 말하지 않았습니다. 워커가 떠 있는지 확인하세요.")
            return 1
        await ear.wait_quiet()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for i, (text, pcm) in enumerate(zip(utterances, clips)):
        stop_idle.set()
        await idle
        start_ts = time.perf_counter()
        end_ts = await play(source, pcm, tail_silence=0.0)
        stop_idle = asyncio.Event()
        idle = asyncio.create_task(keep_silence(source, stop_idle))
        during = sum(start_ts < o <= end_ts for o in ear.onsets)  # 내가 말하는 동안 에이전트가 낸 소리
        onset = await ear.wait_onset_after(end_ts, REPLY_TIMEOUT)
        latency = None if onset is None else onset - end_ts
        label = text if isinstance(text, str) else " / ".join(text)
        print(
            f"[{i+1}/{len(clips)}] {label[:40]}  → "
            f"{'무응답' if latency is None else f'{latency*1000:.0f}ms'}"
            f"{f'  (발화 중 에이전트 소리 {during}회)' if during else ''}"
        )
        with OUT.open("a", encoding="utf-8") as f:
            # client_latency: 내 발화 끝 → 에이전트 첫 소리(쿠션 맞장구 포함). 실제 응답 기준 지연은 latency.jsonl의 total
            f.write(json.dumps({"call_id": room_name, "turn": i, "client_latency": latency,
                                "agent_sounds_during": during, "ts": time.time()}) + "\n")
        await ear.wait_quiet()
        await asyncio.sleep(0.5)

    stop_idle.set()
    await idle
    for t in listeners:
        t.cancel()
    await room.disconnect()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="합성 발신자")
    ap.add_argument("turns", nargs="?", type=int, help="기본 발화 중 앞에서 몇 턴을 쓸지")
    ap.add_argument("--script", type=Path, help="발화 목록 JSON (문자열 또는 문장 목록의 배열)")
    ap.add_argument("--outbound", action="store_true", help="AI가 먼저 건 전화로 재현")
    ap.add_argument("--speak-first", action="store_true",
                    help="에이전트 인사를 기다리지 않고 먼저 말한다 (받는 사람의 '여보세요')")
    ap.add_argument("--identity", default="sim-caller", help="LiveKit 참가자 identity (기억은 이 단위로 쌓인다)")
    args = ap.parse_args()
    lines = json.loads(args.script.read_text(encoding="utf-8")) if args.script else UTTERANCES
    if args.turns:
        lines = lines[: args.turns]
    sys.exit(asyncio.run(main(lines, args.identity, args.outbound, args.speak_first)))
