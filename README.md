# AIF

전화번호를 가진 AI 친구. 전화를 걸고 받는 경험을 기본으로, STT·TTS와 목소리 톤 맥락까지 다룹니다.

설계: [docs/DESIGN.md](docs/DESIGN.md) · 작업 규칙: [CLAUDE.md](CLAUDE.md)

## 지금 단계: 0. 프로토타입

브라우저에서 AI 친구와 통화하고, 턴마다 지연(턴 종료 판정 → LLM 첫 토큰 → TTS 첫 오디오)을 기록합니다.

## 빠른 시작

```bash
cp .env.example .env            # ANTHROPIC_API_KEY, OPENAI_API_KEY 입력
docker compose up -d

cd agent
uv sync
uv run python -m livekit.agents download-files
uv run python -m livekit.agents start src/aif_agent/main.py --dev
```

다른 터미널에서:

```bash
cd agent && uv run python scripts/make_token.py     # 토큰 출력
python3 -m http.server 8000 -d web             # http://localhost:8000 접속, 토큰 붙여넣고 "전화 걸기"
```

통화 후 지연 요약:

```bash
cd agent && uv run python ../bench/summarize.py ../logs/latency.jsonl
```

## 다음 할 일

- [ ] 0단계: 실측 후 관문 A(total p50 ≤ 1초) 판정
- [ ] STT·TTS를 자체 호스팅 OpenAI 호환 서버로 교체하고 지연 비교 (`AIF_STT_BASE_URL`, `AIF_TTS_BASE_URL`)
- [ ] 운율·감정 태그를 LLM 입력에 붙이기
