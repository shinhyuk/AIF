"""사용자 기억 열람·삭제 (앱의 '기억 관리' 화면이 생기기 전 운영용).

사용:
  uv run python scripts/memory.py list <identity>
  uv run python scripts/memory.py delete <memory_id>
  uv run python scripts/memory.py forget <identity>     # 사용자와 통화 기록·기억 전부 삭제
"""

import asyncio
import os
import sys

from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from aif_agent.memory.service import tz  # noqa: E402
from aif_agent.memory.store import MemoryStore  # noqa: E402

load_dotenv("../.env")


async def main(cmd: str, arg: str) -> int:
    store = await MemoryStore.connect(
        os.getenv("AIF_DATABASE_URL") or "postgresql://aif:aif@localhost:5432/aif",
        int(os.getenv("AIF_EMBED_DIM") or 1536),
    )
    try:
        if cmd == "list":
            rows = await store.list_for_identity(arg)
            if not rows:
                print("기억 없음")
            for persona, m in rows:
                due = f" [{m.due_at.astimezone(tz()):%Y-%m-%d %H:%M}]" if m.due_at else ""
                print(f"{m.id:>5} {persona:<6} {m.type:<7} {m.status:<9} {m.content}{due}")
        elif cmd == "delete":
            print("삭제함" if await store.delete_memory(int(arg)) else "없는 id")
        elif cmd == "forget":
            print("전부 삭제함" if await store.forget_user(arg) else "없는 사용자")
        else:
            print(__doc__)
            return 2
    finally:
        await store.close()
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(asyncio.run(main(sys.argv[1], sys.argv[2])))
