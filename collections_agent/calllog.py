"""One JSONL file per call: every turn, tool call, rule check, policy hit and latency figure.

Text fields are PII-masked before they are written. The raw sentence of a policy hit is
kept (masked) so a reviewer can see what the LLM tried to say.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .policy import mask_pii

LOGS = Path(__file__).resolve().parent.parent / "logs" / "calls"
_TEXT_KEYS = {"text", "raw", "spoken", "args", "output"}
LATENCY_KEYS = (
    "end_of_turn_delay",
    "transcription_delay",
    "llm_node_ttft",
    "tts_node_ttfb",
    "e2e_latency",
)


@dataclass
class CallLog:
    call_id: str
    folder: Path = LOGS
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = self.folder / f"{stamp}_{self.call_id}.jsonl"

    def event(self, kind: str, **data: Any) -> dict[str, Any]:
        row: dict[str, Any] = {"t": datetime.now(timezone.utc).isoformat(), "kind": kind}
        for k, v in data.items():
            if k in _TEXT_KEYS:
                v = mask_pii(v if isinstance(v, str) else json.dumps(v, default=str))
            row[k] = v
        self.events.append(row)
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        return row

    def of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]

    def latency_summary(self) -> dict[str, dict[str, float]]:
        """p50 / p95 / max in ms for each latency figure seen on the turns."""
        out: dict[str, dict[str, float]] = {}
        for key in LATENCY_KEYS:
            vals = sorted(
                e["metrics"][key] * 1000
                for e in self.of_kind("turn")
                if isinstance(e.get("metrics"), dict) and key in e["metrics"]
            )
            if not vals:
                continue
            p95 = vals[min(len(vals) - 1, round(0.95 * (len(vals) - 1)))]
            out[key] = {
                "n": len(vals),
                "p50_ms": round(statistics.median(vals)),
                "p95_ms": round(p95),
                "max_ms": round(vals[-1]),
            }
        return out
