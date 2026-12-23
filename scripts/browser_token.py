"""Print a link to talk to the agent from a browser, with the account chosen.

The agent is registered with agent_name="collections-demo", which turns off automatic
dispatch. The token below asks LiveKit to dispatch it into the room when you join.

    .venv/bin/python main.py dev                       # terminal 1: the agent worker
    .venv/bin/python scripts/browser_token.py ACC-2001 # terminal 2: prints the link

Open the link, allow the microphone, and the agent greets you.
Needs LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET in .env.local.

    --practice   call even outside legal hours, and keep no contact history (for testing)
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlencode

from dotenv import load_dotenv
from livekit import api

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env.local")


def main(account_id: str, practice: bool = False) -> None:
    room = f"call-{account_id.lower()}-{uuid.uuid4().hex[:6]}"
    token = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity("borrower")
        .with_name("Borrower")
        .with_ttl(timedelta(hours=1))
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .with_room_config(
            api.RoomConfiguration(
                agents=[
                    api.RoomAgentDispatch(
                        agent_name="collections-demo",
                        metadata=json.dumps({"account_id": account_id, "practice": practice}),
                    )
                ]
            )
        )
        .to_jwt()
    )
    url = os.environ["LIVEKIT_URL"]
    print(f"room:  {room}")
    print("open:  https://meet.livekit.io/custom?" + urlencode({"liveKitUrl": url, "token": token}))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "ACC-1001", practice="--practice" in sys.argv)
