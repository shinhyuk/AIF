# AIF — 전화로 주고받는 AI 친구

설계 문서: `docs/DESIGN.md` (작업 전에 해당 단계 섹션을 먼저 읽을 것)

## 현재 단계

0단계 프로토타입 → 1단계 기능 구현. 지연 실측 결과 클라우드 STT/TTS 구성으로는 관문 A(p50 1초)가
사실상 불가능해(실제 응답 total p50 약 1.9초), 속도보다 기능과 사람 같은 자연스러움을 먼저 만든다는
결정을 내렸다(2026-12). 관문 A는 자체 호스팅 STT/TTS로 바꿀 때 다시 본다.

기능 순서: 장기 기억 → AI가 먼저 거는 전화 → 목소리 톤·감정 인식. 모바일 앱(CallKit)은 그 뒤.

## 구조

- `agent/` — LiveKit Agents 워커 (Python 3.11+). 진입점 `agent/src/aif_agent/main.py`
- `agent/personas/` — 친구 캐릭터 시트 (마크다운)
- `web/` — 테스트용 브라우저 클라이언트 (빌드 없음, CDN)
- `bench/` — 합성 발신자(`sim_call.py`)와 지연 로그 요약
- `agent/src/aif_agent/memory/` — 장기 기억 (postgres+pgvector)
- `docs/PHONE_TEST.md` — 휴대폰 번호로 걸고 받는 테스트 (LiveKit Cloud SIP)
- `docker-compose.yml` — livekit-server(dev), postgres+pgvector, redis

## 원칙

- 자연스러움(기억, 맞장구, 톤)이 지연보다 우선한다. 그래도 지연은 계속 잰다: 파이프라인을 바꾸면 `bench/sim_call.py` + `bench/summarize.py`로 전후 p50/p95를 비교해 커밋 메시지에 남긴다.
- STT/TTS는 OpenAI 호환 `base_url`로 붙인다. 자체 호스팅 모델로 교체할 때 코드 변경 없이 환경변수만 바꾸는 구조를 유지한다.
- LLM 모델명, 음성, 페르소나는 전부 환경변수나 파일로 뺀다. 코드에 하드코딩하지 않는다.
- 친구 응답은 1~2문장 구어체. 프롬프트를 고칠 때 이 제약을 깨지 않는다.

## 하지 않는 것 (설계상 금지)

- AI가 사람이라고 주장하거나 AI임을 부정하는 응답
- 임의 전화번호로 발신하는 기능이나 API
- 사용자 업로드 음성으로 목소리를 복제하는 기능
- 통화 원음 저장 (텍스트와 운율 특징만 저장)

## 명령어

```bash
docker compose up -d                       # livekit, postgres, redis
cd agent && uv sync                        # 의존성 설치
uv run python -m livekit.agents download-files   # VAD·턴 감지 모델 받기 (최초 1회)
uv run python -m livekit.agents start src/aif_agent/main.py --dev
uv run pytest                              # 테스트
uv run python ../bench/summarize.py ../logs/latency.jsonl
```
