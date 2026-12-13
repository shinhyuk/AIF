"""AIF 0단계 음성 에이전트.

방에 사용자가 들어오면 친구 페르소나로 통화를 시작하고, 턴마다 지연을 기록한다.

실행: uv run python -m livekit.agents start src/aif_agent/main.py --dev
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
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
    llm,
    metrics,
)
from livekit.plugins import anthropic, openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from aif_agent import phone
from aif_agent.interject import ClipBank, InterjectConfig, Interjector, load_fillers
from aif_agent.latency import LatencyTracker
from aif_agent.memory import CallMemory, Embedder, Extractor, MemoryStore
from aif_agent.persona import build_instructions, persona_display_name

load_dotenv()
load_dotenv("../.env")
logger = logging.getLogger("aif")
_background: set[asyncio.Task] = set()  # 백그라운드 태스크가 GC로 사라지지 않게 참조 유지


def _env(key: str, default: str | None = None) -> str | None:
    value = os.getenv(key)
    return value if value else default


def _flag(key: str, default: bool) -> bool:
    value = _env(key)
    return default if value is None else value.lower() in ("1", "true", "on")


def build_stt() -> openai.STT:
    kwargs = {"model": _env("AIF_STT_MODEL", "gpt-4o-mini-transcribe"), "language": "ko"}
    if base_url := _env("AIF_STT_BASE_URL"):
        kwargs["base_url"] = base_url  # 자체 호스팅 OpenAI 호환 STT 서버
    # 스트리밍 전사(기본): 말하는 동안 중간 결과가 나와 발화 끝 뒤 STT 확정 대기가 줄어든다.
    # 실측 total p50 2068→1893ms. 일괄 전사는 AIF_STT_REALTIME=0
    kwargs["use_realtime"] = _flag("AIF_STT_REALTIME", True)
    if (silence_ms := _env("AIF_STT_SILENCE_MS")) is not None:
        # realtime 서버 VAD가 발화 끝으로 보는 침묵 길이 (플러그인 기본 350ms)
        kwargs["turn_detection"] = {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 600,
            "silence_duration_ms": int(silence_ms),
        }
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


def build_llm():
    if (stub := _env("AIF_LLM_STUB")) is not None:
        # 측정 전용: 실제 LLM 없이 STT·TTS 구간만 비교할 때 (total은 관문 A 판정에 쓰지 않음)
        from aif_agent.stub_llm import StubLLM

        return StubLLM(ttft=float(stub))
    # Haiku 5.5는 생각(thinking)이 기본으로 켜져 있고 그 토큰도 max_tokens에 들어간다.
    # 상한을 200으로 두었더니 생각만 하다 잘려 한 마디도 못 한 턴이 있었다. 응답 길이는
    # 프롬프트(1~2문장)로 묶고, 상한은 넉넉히, 생각 깊이는 낮게 둔다.
    kwargs = {
        "model": _env("AIF_LLM_MODEL", "claude-haiku-5-5"),
        "max_tokens": int(_env("AIF_LLM_MAX_TOKENS", "1024")),
    }
    if (effort := _env("AIF_LLM_EFFORT", "low")) != "default":
        kwargs["effort"] = effort
    # Claude Code 원격 세션에는 ANTHROPIC_API_KEY가 비어서 들어오므로 별도 이름을 먼저 본다
    if api_key := _env("AIF_ANTHROPIC_API_KEY"):
        kwargs["api_key"] = api_key
    return anthropic.LLM(**kwargs)


class FriendAgent(Agent):
    def __init__(self, memory: CallMemory | None = None) -> None:
        instructions = build_instructions(
            persona=_env("AIF_PERSONA", "haru"),
            speech_level=_env("AIF_SPEECH_LEVEL", "banmal"),
        )
        if memory is not None:
            instructions += "\n\n" + memory.prompt_section()
        super().__init__(instructions=instructions)
        self._memory = memory
        self._recall = _flag("AIF_MEMORY_RECALL", True)
        # 사용자 첫 턴에 한 번만 붙일 지시 (AI가 건 전화에서 상대가 "여보세요"로 먼저 말한 경우)
        self.first_turn_note: str | None = None

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        if note := self.first_turn_note:
            self.first_turn_note = None
            turn_ctx.add_message(role="system", content=note)
        # 사용자 말과 관련된 지난 기억을 이 턴에만 덧붙인다 (대화 기록에는 남지 않음)
        if self._memory is None or not self._recall:
            return
        try:
            note = await self._memory.recall(new_message.text_content or "")
        except Exception:
            logger.exception("기억 검색 실패")
            return
        if note:
            turn_ctx.add_message(role="system", content=note)


GREETING = {
    "in": "전화를 받은 상황이다. 짧게 반갑게 인사해. 기억나는 일이 있으면 하나만 가볍게 꺼내도 된다.",
    "out": (
        "네가 먼저 전화를 걸었고 상대가 방금 받았다. 네 이름을 말하며 짧게 인사하고, "
        "기억나는 일이 있으면 그걸 핑계로 걸었다고 가볍게 말해. 없으면 그냥 목소리 듣고 싶어서 걸었다고 해."
    ),
}


async def open_memory(
    identity: str, room: str, direction: str = "in", channel: str = "app"
) -> tuple[MemoryStore, CallMemory] | None:
    """기억 DB에 붙는다. 실패하면 기억 없이 통화한다."""
    if not _flag("AIF_MEMORY", True):
        return None
    try:
        embedder = Embedder()
        store = await MemoryStore.connect(
            _env("AIF_DATABASE_URL", "postgresql://aif:aif@localhost:5432/aif"), embedder.dim
        )
        persona = _env("AIF_PERSONA", "haru")
        memory = await CallMemory.open(
            store, embedder, identity=identity, persona=persona,
            persona_name=persona_display_name(persona), room=room,
            direction=direction, channel=channel,
        )
        return store, memory
    except Exception:
        logger.exception("기억 DB 연결 실패, 기억 없이 진행")
        return None


def transcript_of(session: AgentSession) -> list[tuple[str, str, datetime]]:
    rows = []
    for item in session.history.items:
        if getattr(item, "type", None) != "message" or item.role not in ("user", "assistant"):
            continue
        if text := (item.text_content or "").strip():
            rows.append((item.role, text, datetime.fromtimestamp(item.created_at, timezone.utc)))
    return rows


def prewarm(proc: JobProcess) -> None:
    # 일괄 STT는 VAD가 발화 끝을 확정해야 전사를 시작하므로 이 침묵 길이가 지연에 그대로 더해진다.
    # 턴 종료 자체는 턴 감지 모델이 판단하니 짧게 잡아도 문장 중간에서 끊겨 답하지는 않는다.
    proc.userdata["vad"] = silero.VAD.load(
        min_silence_duration=float(_env("AIF_VAD_MIN_SILENCE", "0.55"))
    )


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
            # 턴 감지 모델이 "끝났다"고 본 뒤에도 이만큼은 기다린다 (플러그인 기본 0.5s)
            "endpointing": {"min_delay": float(_env("AIF_ENDPOINT_MIN_DELAY", "0.5"))},
            # 사용자가 말을 끝내기 전부터 LLM 생성을 시작해 체감 지연을 줄인다.
            # preemptive_tts면 첫 문장 합성까지 미리 해 둔다 (턴이 이어지면 버려짐)
            "preemptive_generation": {
                "enabled": True,
                "preemptive_tts": _flag("AIF_PREEMPTIVE_TTS", False),
            },
            # 끼어들기(끊을 수 없는 발화) 중에 한 말도 버리지 않는다. 버리면 사용자 턴이
            # 기록되지 않아 Interjector가 끼어들기 뒤 응답을 다시 요청할 수 없다.
            "interruption": {"discard_audio_if_uninterruptible": False},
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

    @session.on("conversation_item_added")
    def _on_item(ev) -> None:
        if getattr(ev.item, "role", None) != "assistant":
            return
        e2e = (getattr(ev.item, "metrics", None) or {}).get("e2e_latency")
        if e2e is not None:
            tracker.on_reply(e2e)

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
    participant = await ctx.wait_for_participant()
    caller = phone.identify(participant, ctx.room.metadata)
    shown = phone.mask_number(caller.identity) if caller.channel == "pstn" else caller.identity
    logger.info("통화 시작: %s %s %s", caller.channel, caller.direction, shown)
    if caller.direction == "out" and not await phone.wait_answered(ctx.room, participant):
        logger.info("상대가 받지 않음")
        ctx.shutdown(reason="no answer")
        return

    opened = await open_memory(caller.identity, ctx.room.name, caller.direction, caller.channel)
    memory = opened[1] if opened else None
    if opened:
        store = opened[0]

        saved: asyncio.Future | None = None

        async def _save(reason: str) -> None:
            # 통화가 끝나면 대화 텍스트를 저장하고 요약·사실·일정을 갱신한다 (원음은 저장하지 않음)
            try:
                await memory.finish(transcript_of(session), Extractor(), reason=reason)
            except Exception:
                logger.exception("기억 저장 실패")
            finally:
                await store.close()

        def save_once(reason: str) -> asyncio.Future:
            nonlocal saved
            if saved is None:
                saved = asyncio.ensure_future(_save(reason))
            return saved

        @session.on("close")
        def _on_close(ev) -> None:
            # 사용자가 끊으면 세션만 닫히고 작업은 남아 있어서, 여기서 저장한 뒤 작업을 끝낸다
            reason = str(getattr(ev.reason, "value", ev.reason))
            save_once(reason).add_done_callback(lambda _: ctx.shutdown(reason="call ended"))

        async def _on_shutdown(reason: str) -> None:
            await save_once(reason)  # 세션 close 없이 작업이 끝나는 경우 대비

        ctx.add_shutdown_callback(_on_shutdown)

    # 설계 원칙: 통화 원음은 저장하지 않는다
    agent = FriendAgent(memory)
    if caller.direction == "out":
        # 전화를 받은 사람이 먼저 "여보세요"라고 하는 게 자연스럽다. 잠깐 기다려 보고
        # 상대가 말을 꺼내면 그 말에 대한 답으로 인사하고, 조용하면 우리가 먼저 말한다.
        agent.first_turn_note = GREETING["out"]
        spoke = asyncio.Event()

        def _on_user_state(ev) -> None:
            if ev.new_state == "speaking":
                spoke.set()

        session.on("user_state_changed", _on_user_state)
    await session.start(agent=agent, room=ctx.room, record=False)
    if caller.direction == "out":
        try:
            await asyncio.wait_for(spoke.wait(), float(_env("AIF_HELLO_WAIT", "2.5")))
        except asyncio.TimeoutError:
            pass
        session.off("user_state_changed", _on_user_state)
        if spoke.is_set():
            return
        agent.first_turn_note = None
    await session.generate_reply(instructions=GREETING[caller.direction])
