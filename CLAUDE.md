# AIF — 전화로 주고받는 AI 친구

설계 문서: `docs/DESIGN.md` (작업 전에 해당 단계 섹션을 먼저 읽을 것)

## 현재 단계

0단계 프로토타입. 목표는 웹 WebRTC로 STT → LLM → TTS 파이프라인을 돌리고 구간별 지연을 실측하는 것.
관문 A(지연 p50 1초 이하)를 통과하기 전에는 앱, 기억, 선발신 기능을 만들지 않는다.

## 구조

- `agent/` — LiveKit Agents 워커 (Python 3.11+). 진입점 `agent/src/aif_agent/main.py`
- `agent/personas/` — 친구 캐릭터 시트 (마크다운)
- `web/` — 테스트용 브라우저 클라이언트 (빌드 없음, CDN)
- `bench/` — 지연 로그 요약 스크립트
- `docker-compose.yml` — livekit-server(dev), postgres+pgvector, redis

## 원칙

- 지연이 최우선 품질 지표다. 파이프라인을 바꾸면 `bench/summarize.py`로 전후 p50/p95를 비교해 커밋 메시지에 남긴다.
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
