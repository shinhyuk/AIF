"""LiveKit에 전화번호 입구(SIP 트렁크)와 배정 규칙을 만든다. 한 번만 실행하면 된다.

사용: uv run python scripts/sip_setup.py

필요한 환경변수 (.env):
  LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET   LiveKit Cloud 프로젝트
  AIF_SIP_NUMBER          사업자에게 산 AI 친구 번호 (예: +12025550123)
  AIF_SIP_ADDRESS         사업자 SIP 주소 (Twilio면 <이름>.pstn.twilio.com)
  AIF_SIP_USERNAME / AIF_SIP_PASSWORD   발신용 SIP 인증 (사업자 콘솔에서 만든 값)
  AIF_ALLOWED_NUMBERS     전화를 주고받을 내 번호 (쉼표 구분, 010-… 가능)

같은 이름(aif-in/aif-out/aif-calls)이 이미 있으면 새로 만들지 않고 id만 보여 준다.
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from livekit import api

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from aif_agent.phone import allowed_numbers, normalize_number  # noqa: E402

load_dotenv("../.env")


def need(name: str) -> str:
    v = os.getenv(name, "").strip()
    if not v:
        sys.exit(f"{name}가 비어 있어요 (.env)")
    return v


async def main() -> None:
    number = normalize_number(need("AIF_SIP_NUMBER")) or sys.exit("AIF_SIP_NUMBER 형식 오류")
    mine = sorted(allowed_numbers()) or sys.exit("AIF_ALLOWED_NUMBERS가 비어 있어요")
    address = need("AIF_SIP_ADDRESS")

    lk = api.LiveKitAPI()
    try:
        ins = {t.name: t for t in (await lk.sip.list_inbound_trunk(api.ListSIPInboundTrunkRequest())).items}
        outs = {t.name: t for t in (await lk.sip.list_outbound_trunk(api.ListSIPOutboundTrunkRequest())).items}
        rules = {r.name: r for r in (await lk.sip.list_dispatch_rule(api.ListSIPDispatchRuleRequest())).items}

        if "aif-in" in ins:
            inbound = ins["aif-in"]
        else:
            # 등록된 내 번호에서 온 전화만 받는다 (모르는 번호가 AI와 통화해 비용이 새지 않게)
            inbound = await lk.sip.create_inbound_trunk(api.CreateSIPInboundTrunkRequest(
                trunk=api.SIPInboundTrunkInfo(
                    name="aif-in", numbers=[number], allowed_numbers=mine, krisp_enabled=True,
                )
            ))
        if "aif-calls" not in rules:
            # 걸려 온 전화마다 새 방(call-…)을 만들고, 방이 생기면 워커가 자동 배정된다
            await lk.sip.create_dispatch_rule(api.CreateSIPDispatchRuleRequest(
                name="aif-calls",
                trunk_ids=[inbound.sip_trunk_id],
                rule=api.SIPDispatchRule(
                    dispatch_rule_individual=api.SIPDispatchRuleIndividual(room_prefix="call-")
                ),
            ))
        if "aif-out" in outs:
            outbound = outs["aif-out"]
        else:
            outbound = await lk.sip.create_outbound_trunk(api.CreateSIPOutboundTrunkRequest(
                trunk=api.SIPOutboundTrunkInfo(
                    name="aif-out", address=address, numbers=[number],
                    auth_username=need("AIF_SIP_USERNAME"), auth_password=need("AIF_SIP_PASSWORD"),
                )
            ))
    finally:
        await lk.aclose()

    print(f"inbound trunk:  {inbound.sip_trunk_id}  (번호 {number}, 받는 상대 {len(mine)}개)")
    print(f"outbound trunk: {outbound.sip_trunk_id}")
    print(f"\n.env에 추가하세요:\nAIF_SIP_OUTBOUND_TRUNK={outbound.sip_trunk_id}")


if __name__ == "__main__":
    asyncio.run(main())
