# 전화번호 통화 테스트

앱 없이 내 휴대폰으로 AI 친구와 통화해 보는 절차. 정식 번호 도입(DESIGN.md 3단계, 070 트렁크)
전에 기능만 확인하는 용도다.

- 걸려 온 전화: 내 휴대폰 → AI 친구 번호 → LiveKit SIP → 에이전트
- AI가 거는 전화: `scripts/call.py 010-…` → LiveKit SIP → 사업자 → 내 휴대폰
- 내 번호(`AIF_ALLOWED_NUMBERS`)와만 주고받는다. 모르는 번호가 건 전화는 받지 않고,
  목록에 없는 번호로는 걸지 않는다 (임의 번호 발신 금지 원칙).
- 기억은 번호 단위로 쌓인다(`tel:+8210…`). 앱 통화 identity와는 따로 쌓인다.

## 준비물

1. **LiveKit Cloud 프로젝트** (무료 등급으로 충분). 로컬 dev 서버에는 SIP 입구가 없다.
   Settings에서 URL(`wss://….livekit.cloud`), API key/secret, SIP URI(`sip:….sip.livekit.cloud`)를 확인한다.
2. **SIP 트렁크 사업자와 번호**. 예: Twilio
   - 전화번호 하나 구매 (국내 번호는 서류가 필요해 미국 번호가 가장 빠름. 이 경우 내 휴대폰에서 거는 건 국제전화 요금)
   - Elastic SIP Trunking에서 트렁크 생성
     - Origination URI: LiveKit SIP URI
     - Termination: 도메인(`<이름>.pstn.twilio.com`)과 Credential List(아이디/비밀번호) 생성
   - 구매한 번호를 이 트렁크에 연결
   - 체험 계정은 인증한 번호로만 걸 수 있다. 내 010 번호를 Verified Caller ID로 등록
3. **워커를 돌릴 컴퓨터**. LiveKit Cloud가 워커에 직접 붙는 게 아니라 워커가 Cloud로 나가는
   구조라 공인 IP는 필요 없다. 다만 Claude Code 원격 컨테이너에서는 LiveKit Cloud 호스트가
   막혀 있고 API secret을 환경 변수에 둘 수 없어, 내 컴퓨터에서 돌리는 것이 간단하다.

## .env

```bash
LIVEKIT_URL=wss://<프로젝트>.livekit.cloud
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...

AIF_SIP_NUMBER=+1...                     # 산 번호
AIF_SIP_ADDRESS=<이름>.pstn.twilio.com
AIF_SIP_USERNAME=...                     # Credential List 값
AIF_SIP_PASSWORD=...
AIF_ALLOWED_NUMBERS=010-1234-5678        # 내 번호 (쉼표로 여러 개)
```

## 실행

```bash
docker compose up -d postgres            # 기억 DB (livekit 컨테이너는 필요 없음)
cd agent
uv run python scripts/sip_setup.py       # 최초 1회. 출력된 AIF_SIP_OUTBOUND_TRUNK를 .env에 추가
uv run python -m livekit.agents start src/aif_agent/main.py
```

- 받기 테스트: 내 휴대폰으로 AI 친구 번호에 건다. 워커 로그에 `통화 시작: pstn in +82****5678`
- 걸기 테스트: `uv run python scripts/call.py 010-1234-5678` → 휴대폰이 울리고, 받으면 친구가 먼저 인사
- 기억 확인: `uv run python scripts/memory.py list tel:+821012345678`

## 주의

- 전화망은 8kHz 협대역이다. STT 인식률과 TTS 음질이 앱 통화보다 떨어지는지 같이 본다.
- 통화 원음은 저장하지 않는다 (LiveKit 녹음·egress를 켜지 않는다).
