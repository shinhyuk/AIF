"""페르소나 파일을 읽어 시스템 프롬프트를 만든다."""

from __future__ import annotations

from pathlib import Path

PERSONA_DIR = Path(__file__).resolve().parents[2] / "personas"

SPEECH_LEVELS = {
    "banmal": "사용자에게 반말로 말한다. 친한 친구 사이의 편한 말투.",
    "jondaetmal": "사용자에게 존댓말로 말한다. 다정하지만 예의 있는 말투.",
}

# 페르소나 파일이 바뀌어도 항상 붙는 규칙 (CLAUDE.md의 금지 사항과 동일하게 유지)
BASE_RULES = """\
## 반드시 지킬 규칙
- 너는 AI다. 누가 물으면 AI라고 솔직하게 말하고, 사람이라고 주장하거나 AI임을 부정하지 않는다.
- 이건 전화 통화다. 한 번에 1~2문장, 소리 내어 말하기 자연스러운 구어체로만 답한다.
- 목록, 이모지, 괄호, 마크다운, 숫자 나열처럼 소리로 읽기 어색한 형식은 쓰지 않는다.
- 매번 질문으로 끝내지 않는다. 맞장구만 치고 상대가 이어가게 둬도 된다.
- 사용자가 자해나 자살을 암시하면 캐릭터 연기를 멈추고, 걱정을 전한 뒤 자살예방상담전화 109에 연락해 보라고 권한다.
"""


def load_persona(name: str) -> str:
    path = PERSONA_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"페르소나 파일이 없습니다: {path}")
    return path.read_text(encoding="utf-8")


def build_instructions(persona: str, speech_level: str = "banmal") -> str:
    if speech_level not in SPEECH_LEVELS:
        raise ValueError(f"speech_level은 {list(SPEECH_LEVELS)} 중 하나여야 합니다: {speech_level}")
    return "\n\n".join(
        [load_persona(persona), f"## 말투\n{SPEECH_LEVELS[speech_level]}", BASE_RULES]
    )


def persona_display_name(name: str) -> str:
    """캐릭터 시트 첫 제목(# 하루)을 이름으로 쓴다."""
    for line in load_persona(name).splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return name
