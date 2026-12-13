"""AI 친구가 등록된 내 번호로 전화를 건다 (전화번호 통화 테스트용).

사용: uv run python scripts/call.py 010-1234-5678

설계상 임의 번호로는 걸지 않는다. AIF_ALLOWED_NUMBERS(쉼표 구분)에 넣어 둔
본인 번호가 아니면 거절한다. 필요한 환경변수: LIVEKIT_URL/API_KEY/API_SECRET,
AIF_SIP_OUTBOUND_TRUNK (scripts/sip_setup.py가 출력한 outbound trunk id).
"""

import asyncio
import json
import os
import sys
import time

from dotenv import load_dotenv
from google.protobuf.duration_pb2 import Duration
from livekit import api

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from aif_agent.phone import allowed_numbers, mask_number, normalize_number, phone_identity  # noqa: E402

load_dotenv("../.env")


async def main(raw: str) -> int:
    number = normalize_number(raw)
    if not number:
        print("번호 형식이 이상해요 (예: 010-1234-5678, +821012345678)")
        return 2
    if number not in allowed_numbers():
        print(f"{mask_number(number)}는 AIF_ALLOWED_NUMBERS에 없어서 걸지 않아요")
        return 2
    trunk = os.getenv("AIF_SIP_OUTBOUND_TRUNK")
    if not trunk:
        print("AIF_SIP_OUTBOUND_TRUNK가 없어요 (scripts/sip_setup.py 먼저)")
        return 2

    room = f"out-{int(time.time())}"
    lk = api.LiveKitAPI()
    try:
        # 방 metadata로 에이전트에게 'AI가 건 전화'임을 알린다. 방이 생기면 워커가 자동 배정된다.
        await lk.room.create_room(
            api.CreateRoomRequest(name=room, metadata=json.dumps({"direction": "out"}),
                                  empty_timeout=30)
        )
        print(f"{mask_number(number)}로 거는 중… (방 {room})")
        try:
            await lk.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=room,
                    sip_trunk_id=trunk,
                    sip_call_to=number,
                    participant_identity=phone_identity(number),
                    participant_name="me",
                    wait_until_answered=True,
                    ringing_timeout=Duration(seconds=40),
                )
            )
        except api.TwirpError as e:
            print(f"연결 안 됨: {e.message} ({e.metadata.get('sip_status_code', '')})")
            await lk.room.delete_room(api.DeleteRoomRequest(room=room))
            return 1
        print("받았어요. 통화가 끝나면 방은 자동으로 닫혀요.")
    finally:
        await lk.aclose()
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(asyncio.run(main(sys.argv[1])))
