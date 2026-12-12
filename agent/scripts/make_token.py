"""테스트 클라이언트용 LiveKit 접속 토큰을 만든다.

사용: uv run python scripts/make_token.py [room] [identity]
"""

import os
import sys

from dotenv import load_dotenv
from livekit import api

load_dotenv("../.env")

room = sys.argv[1] if len(sys.argv) > 1 else "aif-test"
identity = sys.argv[2] if len(sys.argv) > 2 else "tester"

token = (
    api.AccessToken(os.getenv("LIVEKIT_API_KEY", "devkey"), os.getenv("LIVEKIT_API_SECRET", "secret"))
    .with_identity(identity)
    .with_grants(api.VideoGrants(room_join=True, room=room))
    .to_jwt()
)
print(token)
