"""Split a token stream into sentences, so each one can be checked before it is spoken."""

from __future__ import annotations

import re

_END = re.compile(r"[.!?]+[\"')\]]*\s+")
_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|No|vs|etc|e\.g|i\.e|Jl|Bpk|Sdr)\.\s+$", re.I)
_MAX_CHARS = 220  # very long run-ons are cut at a comma so audio is not held back


class SentenceBuffer:
    def __init__(self) -> None:
        self._buf = ""

    def push(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        start = 0
        for m in _END.finditer(self._buf):
            candidate = self._buf[start : m.end()]
            if _ABBREV.search(candidate):
                continue
            out.append(candidate.strip())
            start = m.end()
        self._buf = self._buf[start:]
        if len(self._buf) > _MAX_CHARS:
            cut = self._buf.rfind(", ", 0, _MAX_CHARS)
            if cut > 40:
                out.append(self._buf[: cut + 1].strip())
                self._buf = self._buf[cut + 2 :]
        return [s for s in out if s]

    def flush(self) -> str | None:
        rest, self._buf = self._buf.strip(), ""
        return rest or None


# --- Model output hygiene -----------------------------------------------------------------

# Reasoning blocks some open models write into the reply text when the server has no
# reasoning parser: Gemma 4 "<|channel>thought ... <channel|>", Qwen "<think> ... </think>".
_HIDDEN_BLOCKS = (("<|channel>", "<channel|>"), ("<think>", "</think>"))


class HiddenTextFilter:
    """Drops reasoning blocks from a token stream, even when a marker is split over chunks."""

    def __init__(self, blocks: tuple[tuple[str, str], ...] = _HIDDEN_BLOCKS) -> None:
        self._blocks = blocks
        self._buf = ""
        self._close: str | None = None  # the closing marker we are waiting for, if inside

    def push(self, text: str) -> str:
        self._buf += text
        out: list[str] = []
        while True:
            if self._close is not None:
                i = self._buf.find(self._close)
                if i < 0:
                    self._buf = self._buf[-(len(self._close) - 1) :]  # a split marker may follow
                    break
                self._buf = self._buf[i + len(self._close) :]
                self._close = None
                continue
            hits = [(self._buf.find(o), o, c) for o, c in self._blocks if o in self._buf]
            if not hits:
                keep = self._partial_open_suffix()
                out.append(self._buf[: len(self._buf) - keep])
                self._buf = self._buf[len(self._buf) - keep :]
                break
            i, opener, closer = min(hits)
            out.append(self._buf[:i])
            self._buf = self._buf[i + len(opener) :]
            self._close = closer
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self._close is not None else self._buf
        self._buf, self._close = "", None
        return rest

    def _partial_open_suffix(self) -> int:
        """Length of the longest tail of the buffer that could start an opening marker."""
        best = 0
        for opener, _ in self._blocks:
            for n in range(1, len(opener)):
                if self._buf.endswith(opener[:n]):
                    best = max(best, n)
        return best


# Letters a Latin-script call may contain: ASCII, Latin-1 and Latin Extended, combining
# accents and Latin Extended Additional (Vietnamese: "ị", "ố", "ễ"), general punctuation
# (curly quotes, dashes), currency signs (such as the peso and dong signs).
_OFF_SCRIPT = re.compile("[^\\x00-\\u024f\\u0300-\\u036f\\u1e00-\\u1eff\\u2000-\\u206f\\u20a0-\\u20cf]")
_SPECIAL_TOKEN = re.compile(r"<\|?[a-z_]+\|?>|<\|[^>]*\|>")


def clean_sentence(text: str, latin_only: bool = True) -> tuple[str, str]:
    """Remove leftover special tokens and, for Latin-script languages, characters from other
    scripts (a stray CJK token is a known small-model failure). Returns (clean, removed)."""
    removed: list[str] = _SPECIAL_TOKEN.findall(text)
    text = _SPECIAL_TOKEN.sub("", text)
    if latin_only:
        removed += _OFF_SCRIPT.findall(text)
        text = _OFF_SCRIPT.sub("", text)
    return re.sub(r"\s{2,}", " ", text).strip(), "".join(removed)
