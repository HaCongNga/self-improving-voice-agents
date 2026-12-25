"""Maya's timing over all calls of one run, from LiveKit's per-turn metrics in the
<call id>.history.json files (maya adapter, MAYA_DUMP_DIR).

  e2e_latency     caller stops speaking -> Maya's first audio (LiveKit's own measure)
  llm_node_ttft   LLM request -> first token
  tts_node_ttfb   first text to TTS -> first audio
  end_of_turn_delay  caller stops speaking -> turn judged finished (VAD + turn detector)
  cut off         share of Maya's replies marked interrupted

usage: python latency.py calls/<run name> [more run dirs...]
"""

import glob
import json
import os
import statistics
import sys


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def summarize(run_dir: str) -> None:
    keys = {"e2e_latency": [], "llm_node_ttft": [], "tts_node_ttfb": [], "end_of_turn_delay": []}
    replies = cut = calls = 0
    for f in sorted(glob.glob(os.path.join(run_dir, "*.history.json"))):
        calls += 1
        for it in json.load(open(f))["history"]["items"]:
            if it.get("type") != "message":
                continue
            m = it.get("metrics") or {}
            for k in keys:
                if isinstance(m.get(k), (int, float)) and m[k] > 0:
                    keys[k].append(m[k])
            if it["role"] == "assistant":
                replies += 1
                cut += bool(it.get("interrupted"))
    print(f"== {run_dir}: {calls} calls, {replies} replies, cut off {cut} ({100 * cut / max(replies, 1):.0f}%)")
    for k, xs in keys.items():
        if xs:
            print(f"  {k:18s} n={len(xs):4d}  median {statistics.median(xs):5.2f} s  p90 {pct(xs, 0.9):5.2f} s  max {max(xs):5.2f} s")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        summarize(d)
