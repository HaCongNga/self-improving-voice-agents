"""Score the ASR test results and write selfhost/asr_bench/RESULTS.md (run with selfhost/.venv)."""

from __future__ import annotations

import glob
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from num2words import num2words

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""


def words(text: str, lang: str) -> list[str]:
    t = text.lower()
    while True:  # 18.500.000 or 1,250 -> 18500000 / 1250
        t2 = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", t)
        if t2 == t:
            break
        t = t2
    t = t.replace("rp", " ")
    t = re.sub(r"\d+", lambda m: " " + num2words(int(m.group()), lang=lang) + " ", t)
    return re.sub(r"[^\w\s]", " ", t).replace("_", " ").split()


def edits(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)]


def wer(pairs: list[tuple[str, str, str]]) -> tuple[float, int]:
    e = n = 0
    for ref, hyp, lang in pairs:
        r = words(ref, lang)
        e, n = e + edits(r, words(hyp, lang)), n + len(r)
    return e / max(n, 1), n


def load(pattern: str) -> list[dict]:
    """Result files of the real run, or of the smoke run when SUFFIX is _smoke."""
    files = sorted(glob.glob(str(RES / pattern)))
    files = [f for f in files if ("_smoke" in f) == (SUFFIX == "_smoke")]
    return [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]


def main() -> None:
    meta = {m["id"]: m for m in json.loads((HERE / "data/clips.json").read_text(encoding="utf-8"))}
    out = ["# ASR tests (Whisper large-v3-turbo)", ""]
    LN = {"en": "English", "vi": "Vietnamese", "id": "Indonesian"}

    # --- speed ---
    runs = load("*_speed_*.json")
    by_engine = defaultdict(list)
    for r in runs:
        by_engine[r["engine"]].append(r)
    names = {"openai": "OpenAI whisper, fp16", "fw-fp16": "faster-whisper, fp16", "fw-int8": "faster-whisper, int8 (live agent)"}
    out += ["## Speed, memory, accuracy", "",
            "| Engine | One sentence, median ms (each round) | p90 ms | Long recording, beam 5, ms (en / vi) | GPU memory | Word error rate en / vi / id |",
            "|---|---|---|---|---|---|"]
    base_short = base_long = None
    summary = {}
    for eng in ("openai", "fw-fp16", "fw-int8"):
        rs = by_engine.get(eng, [])
        if not rs:
            continue
        med_rounds = [st.median([min(i["ms"]) for i in r["items"]]) for r in rs]
        allms = sorted(min(i["ms"]) for r in rs for i in r["items"])
        p90 = allms[int(len(allms) * 0.9)]
        longs = {l["lang"]: min(x for r in rs for ll in r["long"] if ll["lang"] == l["lang"] for x in ll["ms"])
                 for l in rs[0]["long"]}
        w = {lang: wer([(meta[i["id"]]["text"], i["text"], lang) for i in rs[0]["items"] if i["lang"] == lang])[0]
             for lang in ("en", "vi", "id")}
        mem = max(r["gpu_mb"] for r in rs)
        summary[eng] = (st.median(med_rounds), sum(longs.values()))
        out.append(f"| {names[eng]} | {' / '.join(f'{m:.0f}' for m in med_rounds)} | {p90:.0f} | "
                   f"{longs.get('en', 0):.0f} / {longs.get('vi', 0):.0f} | {mem:,} MB | "
                   f"{w['en']:.1%} / {w['vi']:.1%} / {w['id']:.1%} |")
    if "openai" in summary:
        bs, bl = summary["openai"]
        out += ["", "Speed-up against OpenAI's code (median of rounds; long = en + vi together):", ""]
        for eng, (s, l) in summary.items():
            if eng != "openai":
                out.append(f"- {names[eng]}: one sentence {bs / s:.2f}x, long recording {bl / l:.2f}x")
    if runs:
        audio = {l["lang"]: l["audio_s"] for l in runs[0]["long"]}
        out += ["", f"Long recordings: all clips of a language joined with 0.6 s gaps "
                f"({audio.get('en')} s English, {audio.get('vi')} s Vietnamese). Times are the best of the "
                "runs; one-sentence times are each clip's best of 3, then the median over clips."]

    # --- language detection ---
    lang = load("fw-int8_lang_*.json")
    if lang:
        items = lang[0]["items"]
        out += ["", "## Language left unset (auto-detect), faster-whisper int8", "",
                "| Language | Detected right | Wrong guesses | WER with auto-detect | WER with language set |", "|---|---|---|---|---|"]
        fixed = {i["id"]: i for i in by_engine["fw-int8"][0]["items"]} if by_engine.get("fw-int8") else {}
        for lg in ("en", "vi", "id"):
            xs = [i for i in items if i["lang"] == lg]
            if not xs:
                continue
            ok = sum(i["language"] == lg for i in xs)
            wrong = defaultdict(int)
            for i in xs:
                if i["language"] != lg:
                    wrong[i["language"]] += 1
            wa = wer([(meta[i["id"]]["text"], i["text"], lg) for i in xs])[0]
            wf = wer([(meta[i["id"]]["text"], fixed[i["id"]]["text"], lg) for i in xs if i["id"] in fixed])[0] if fixed else float("nan")
            out.append(f"| {LN[lg]} | {ok}/{len(xs)} | {dict(wrong) or '-'} | {wa:.1%} | {wf:.1%} |")
        short = [i for i in items if len(meta[i["id"]]["text"].split()) <= 4]
        if short:
            out += ["", f"Sentences of 4 words or fewer: {sum(i['language'] == i['lang'] for i in short)}/{len(short)} detected right."]
        misses = [i for i in items if i["language"] != i["lang"]]
        for i in misses[:8]:
            out.append(f"- said ({i['lang']}): \"{meta[i['id']]['text']}\" -> detected {i['language']} "
                       f"(p {i.get('language_probability')}): \"{i['text']}\"")

    # --- noise ---
    noise = load("fw-int8_noise_*.json")
    vad = json.loads((RES / "vad.json").read_text()) if (RES / "vad.json").exists() and not SUFFIX else []
    if noise:
        items = noise[0]["items"]
        out += ["", "## Background noise, faster-whisper int8 + LiveKit's Silero VAD rule", "",
                "| Noise | SNR | WER en | WER vi | VAD: false start (en+vi) | VAD: turn ended in 1.5 s |",
                "|---|---|---|---|---|---|"]
        groups = [("clean", None)] + [(n, s) for n in ("pink", "babble") for s in (20, 10, 5, 0)]
        for n, s in groups:
            xs = [i for i in items if i["noise"] == n and i["snr"] == s]
            if not xs:
                continue
            we = wer([(meta[i["id"]]["text"], i["text"], "en") for i in xs if i["lang"] == "en"])[0]
            wv = wer([(meta[i["id"]]["text"], i["text"], "vi") for i in xs if i["lang"] == "vi"])[0]
            vs = [v for v in vad if v["noise"] == n and v["snr"] == s]
            fs = f"{sum(v['false_start'] for v in vs)}/{len(vs)}" if vs else "-"
            en = f"{sum(v['ended'] for v in vs)}/{len(vs)}" if vs else "-"
            out.append(f"| {n} | {'-' if s is None else f'{s} dB'} | {we:.1%} | {wv:.1%} | {fs} | {en} |")
        out += ["", "Examples at babble 5 dB:"]
        for i in [i for i in items if i["noise"] == "babble" and i["snr"] == 5][:0] + \
                 [i for i in items if i["noise"] == "babble" and i["snr"] == 5 and i["id"] in ("c000", "c001", "c026", "c027", "c030")]:
            out.append(f"- said: \"{meta[i['id']]['text']}\"\n  heard: \"{i['text']}\"")
    (HERE / f"RESULTS{SUFFIX}.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
