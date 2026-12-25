"""Print one Maya call from its <call id>.history.json (written by the maya adapter when
MAYA_DUMP_DIR is set): what Maya heard (Whisper text), what she said, her tool calls and
their results, with seconds from the start of the call.

usage: python show_call.py <history.json | dir with history files> [--full]
"""

import glob
import json
import os
import sys


def show(path: str, full: bool) -> None:
    d = json.load(open(path))
    print(f"== {os.path.basename(path)}  LLM={d.get('llm')}  text_stats={d.get('text_stats')}")
    t0 = None
    cut = None if full else 300
    for it in d["history"]["items"]:
        ts = it.get("created_at")
        if ts and t0 is None:
            t0 = ts
        rel = f"{ts - t0:6.1f}s" if ts and t0 else "      "
        ty = it.get("type")
        if ty == "message":
            txt = " ".join(c if isinstance(c, str) else str(c) for c in it.get("content", []))
            flag = " [interrupted]" if it.get("interrupted") else ""
            print(f"[{rel}] {it['role'].upper()}{flag}: {txt[:cut]}")
        elif ty == "function_call":
            print(f"[{rel}] CALL {it['name']}({it['arguments'][:cut]})")
        elif ty == "function_call_output":
            err = " ERROR" if it.get("is_error") else ""
            print(f"[{rel}] RESULT{err}: {str(it.get('output'))[:cut]}")


if __name__ == "__main__":
    target = sys.argv[1]
    full = "--full" in sys.argv
    files = sorted(glob.glob(os.path.join(target, "*.history.json"))) if os.path.isdir(target) else [target]
    for f in files:
        show(f, full)
