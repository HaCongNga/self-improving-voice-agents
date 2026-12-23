"""A fake LLM that plays back a script, so whole conversations run offline in tests.

Each call to chat() takes the next Reply. Text is streamed in small pieces, like tokens,
so the sentence splitter and the policy check see a realistic stream.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from livekit.agents import llm
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN


@dataclass
class Reply:
    text: str = ""
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


class ScriptedLLM(llm.LLM):
    def __init__(self, script: list[Reply]) -> None:
        super().__init__()
        self.script = list(script)
        self.requests: list[llm.ChatContext] = []

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options=DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls=NOT_GIVEN,
        tool_choice=NOT_GIVEN,
        extra_kwargs=NOT_GIVEN,
    ) -> llm.LLMStream:
        self.requests.append(chat_ctx.copy())
        reply = self.script.pop(0) if self.script else Reply()
        return _Stream(self, reply, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


class _Stream(llm.LLMStream):
    def __init__(self, owner: ScriptedLLM, reply: Reply, **kwargs: Any) -> None:
        super().__init__(owner, **kwargs)
        self._reply = reply

    async def _run(self) -> None:
        rid = uuid.uuid4().hex
        text = self._reply.text
        for i in range(0, len(text), 6):
            self._event_ch.send_nowait(
                llm.ChatChunk(id=rid, delta=llm.ChoiceDelta(role="assistant", content=text[i : i + 6]))
            )
        for n, (name, args) in enumerate(self._reply.calls):
            call = llm.FunctionToolCall(
                name=name, arguments=json.dumps(args), call_id=f"call_{rid[:6]}_{n}"
            )
            self._event_ch.send_nowait(
                llm.ChatChunk(id=rid, delta=llm.ChoiceDelta(role="assistant", tool_calls=[call]))
            )
