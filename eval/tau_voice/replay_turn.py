"""Replay one Maya turn against a vLLM server to see the raw model output.

usage: TAU2_DIR=... replay_turn.py HISTORY_JSON RUN_NAME CUT_INDEX URL MODEL [stream|nostream]
Sends the system prompt + tools + history items before CUT_INDEX (the item that went wrong)
exactly as LiveKit would, at temperature 0, thinking off, and prints what came back:
the text (with special tokens kept) and any parsed tool calls.
"""
import json
import os
import sys

import requests

from tau2.agent.discrete_time_audio_native_agent import (
    AUDIO_NATIVE_SYSTEM_PROMPT_PLAIN,
    CASCADED_MODEL_INSTRUCTION,
)
from tau2.registry import registry

hist_path, run_name, cut, url, model = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
stream = (sys.argv[6] if len(sys.argv) > 6 else "stream") == "stream"
res = json.load(open(os.path.join(os.environ["TAU2_DIR"], "data/simulations", run_name, "results.json")))
policy = res["info"]["environment_info"]["policy"]
system = AUDIO_NATIVE_SYSTEM_PROMPT_PLAIN.format(agent_instruction=CASCADED_MODEL_INSTRUCTION, domain_policy=policy)
env = registry.get_env_constructor(res["info"]["environment_info"]["domain_name"])()
tools = [t.openai_schema for t in env.get_tools()]

items = json.load(open(hist_path))["history"]["items"][:cut]
msgs = [{"role": "system", "content": system}]
for it in items:
    t = it.get("type")
    if t == "message" and it["role"] in ("user", "assistant"):
        text = " ".join(c for c in it.get("content") or [] if isinstance(c, str))
        if text:
            msgs.append({"role": it["role"], "content": text})
    elif t == "function_call":
        call = {"id": it["call_id"], "type": "function", "function": {"name": it["name"], "arguments": it["arguments"]}}
        if msgs[-1]["role"] == "assistant" and msgs[-1].get("tool_calls") is not None:
            msgs[-1]["tool_calls"].append(call)
        else:
            msgs.append({"role": "assistant", "content": None, "tool_calls": [call]})
    elif t == "function_call_output":
        msgs.append({"role": "tool", "tool_call_id": it["call_id"], "content": it["output"]})

body = {"model": model, "messages": msgs, "tools": tools, "temperature": 0, "stream": stream,
        "skip_special_tokens": False, "chat_template_kwargs": {"enable_thinking": False}}
print(f"{len(msgs)} messages, last: {msgs[-1]['role']}  stream={stream}")
r = requests.post(f"{url}/chat/completions", json=body, stream=stream, timeout=120)
r.raise_for_status()
if not stream:
    m = r.json()["choices"][0]["message"]
    print("content:", repr(m.get("content")))
    print("reasoning:", repr(m.get("reasoning_content") or m.get("reasoning")))
    print("tool_calls:", json.dumps(m.get("tool_calls")))
else:
    content, reasoning, calls = "", "", []
    for line in r.iter_lines():
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        d = json.loads(line[6:])["choices"][0]["delta"]
        content += d.get("content") or ""
        if os.environ.get("SHOW_DELTAS"):
            print("  delta:", json.dumps(d)[:160])
        reasoning += d.get("reasoning_content") or d.get("reasoning") or ""
        for tc in d.get("tool_calls") or []:
            calls.append(tc)
    print("content:", repr(content))
    print("reasoning:", repr(reasoning))
    print("tool_call deltas:", json.dumps(calls)[:400])
