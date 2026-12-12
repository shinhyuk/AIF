"""AIF 0단계 음성 에이전트.

방에 사용자가 들어오면 친구 페르소나로 통화를 시작하고, 턴마다 지연을 기록한다.

실행: uv run python -m livekit.agents start src/aif_agent/main.py --dev
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from livekit.agents import (
    NOT_GIVEN,
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    metrics,
)
from livekit.plugins import anthropic, openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from aif_agent.interject import ClipBank, InterjectConfig, Interjector, load_fillers
from aif_agent.latency import LatencyTracker
from aif_agent.persona import build_instructions

load_dotenv()
load_dotenv("../.env")
logger = logging.getLogger("aif")
_background: set[asyncio.Task] = set()  # 백그라운드 태스크가 GC로 사라지지 않게 참조 유지


def _env(key: str, default: str | None = None) -> str | None:
    value = os.getenv(key)
    return value if value else default


def build_stt() -> openai.STT:
    kwargs = {"model": _env("AIF_STT_MODEL", "gpt-4o-mini-transcribe"), "language": "ko"}
    if base_url := _env("AIF_STT_BASE_URL"):
        kwargs["base_url"] = base_url  # 자체 호스팅 OpenAI 호환 STT 서버
    if (realtime := _env("AIF_STT_REALTIME")) is not None:
        # 스트리밍 전사: 말하는 동안 중간 결과가 나와 발화 끝 뒤 STT 확정 대기가 줄어든다
        kwargs["use_realtime"] = realtime.lower() in ("1", "true", "on")
    return openai.STT(**kwargs)


def build_tts() -> openai.TTS:
    kwargs = {
        "model": _env("AIF_TTS_MODEL", "gpt-4o-mini-tts"),
        "voice": _env("AIF_TTS_VOICE", "alloy"),
        # pcm은 디코딩이 없어 mp3(플러그인 기본)보다 첫 오디오가 빠르다 (실측 p50 587→488ms)
        "response_format": _env("AIF_TTS_FORMAT", "pcm"),
    }
    if base_url := _env("AIF_TTS_BASE_URL"):
        kwargs["base_url"] = base_url  # 자체 호스팅 OpenAI 호환 TTS 서버
    return openai.TTS(**kwargs)


def build_llm() -> anthropic.LLM:
    # 짧은 구어체 응답만 필요하므로 토큰 상한을 낮게 잡아 꼬리 지연을 줄인다
    return anthropic.LLM(model=_env("AIF_LLM_MODEL", "claude-haiku-5-5"), max_tokens=200)


class FriendAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=build_instructions(
                persona=_env("AIF_PERSONA", "haru"),
                speech_level=_env("AIF_SPEECH_LEVEL", "banmal"),
            )
        )


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


def livekit_http_proxy():
    """로컬 LiveKit이면 프록시를 끈다.

    livekit-agents 워커는 NO_PROXY를 보지 않고 HTTPS_PROXY를 그대로 쓴다. 프록시가 있는
    환경에서 ws://localhost:7880 접속까지 프록시로 나가 405로 실패하는 것을 막는다.
    """
    host = urlparse(_env("LIVEKIT_URL", "") or "").hostname
    return None if host in {"localhost", "127.0.0.1", "::1"} else NOT_GIVEN


server = AgentServer(setup_fnc=prewarm, http_proxy=livekit_http_proxy())


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    tracker = LatencyTracker(
        _env("AIF_LATENCY_LOG", "../logs/latency.jsonl"), call_id=ctx.room.name
    )
    tts = build_tts()
    speech_level = _env("AIF_SPEECH_LEVEL", "banmal")

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=build_stt(),
        llm=build_llm(),
        tts=tts,
        turn_handling={
            "turn_detection": MultilingualModel(),
            # 사용자가 말을 끝내기 전부터 LLM 생성을 시작해 체감 지연을 줄인다
            "preemptive_generation": {"enabled": True},
        },
    )

    @session.on("metrics_collected")
    def _on_metrics(ev: MetricsCollectedEvent) -> None:
        m = ev.metrics
        metrics.log_metrics(m)
        if isinstance(m, metrics.EOUMetrics) and m.speech_id:
            tracker.on_eou(m.speech_id, m.end_of_utterance_delay, m.transcription_delay)
        elif isinstance(m, metrics.LLMMetrics) and m.speech_id:
            tracker.on_llm(m.speech_id, m.ttft)
        elif isinstance(m, metrics.TTSMetrics) and m.speech_id:
            tracker.on_tts(m.speech_id, m.ttfb)

    # 맞장구·끼어들기. 맞장구 음성은 미리 합성해 두고 준비되기 전까지는 내지 않는다.
    interject_cfg = InterjectConfig.from_env()
    if interject_cfg.enabled:
        clips = ClipBank(
            tts,
            load_fillers(speech_level),
            cache_dir=Path(_env("AIF_CLIP_CACHE", "../logs/clips")),
            max_ms=int(_env("AIF_ACK_MAX_MS", "900")),
            voice_key=f"{_env('AIF_TTS_BASE_URL', '')}|{_env('AIF_TTS_MODEL', '')}|{_env('AIF_TTS_VOICE', '')}",
        )
        _background.add(task := asyncio.create_task(clips.load()))
        task.add_done_callback(_background.discard)
        Interjector(session, clips, interject_cfg, on_event=tracker.on_interject).attach()

    await ctx.connect()
    # 설계 원칙: 통화 원음은 저장하지 않는다
    await session.start(agent=FriendAgent(), room=ctx.room, record=False)
    await session.generate_reply(instructions="전화를 받은 상황이다. 짧게 반갑게 인사해.")
