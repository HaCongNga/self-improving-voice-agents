"""Per-market rule packs.

One rules engine, one config pack per market. Each field says whether it comes from
law/regulation or is company policy invented for this demo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Market:
    code: str
    language: str  # BCP-47 tag handed to STT and TTS
    currency: str
    minor_per_major: int  # 100 for USD/PHP cents, 1 for IDR and VND
    round_to_minor: int  # instalments are rounded up to this many minor units

    # --- law / regulation ---
    call_start: time  # earliest local time a call may start
    call_end: time  # calls must start before this local time
    call_days: frozenset[int]  # 0 = Monday ... 6 = Sunday
    holidays: frozenset[date]
    max_calls_per_7_days: int | None  # None = no numeric cap in the rule
    quiet_days_after_conversation: int | None
    max_reminders_per_day: int | None  # VN: dials per local calendar day; None = no cap
    window_waived_after_dpd: int | None  # PH: hours rule lifted when over N days past due
    debt_collector_disclosure: bool  # US Reg F 1006.18(e) "Mini-Miranda"
    calls_as_creditor: bool  # VN: debt-collection agencies are a banned business, so the
    # lender calls in its own name and the greeting already names it
    rule_sources: tuple[str, ...]

    # --- company policy (made up for the demo) ---
    min_instalment_minor: int
    min_hardship_instalment_minor: int
    max_plan_months: int
    max_hardship_months: int
    promise_window_days: int  # first payment must be within this many days


def _holidays(code: str) -> frozenset[date]:
    path = DATA / f"holidays_{code.lower()}.json"
    if not path.exists():
        return frozenset()
    rows = json.loads(path.read_text())["dates"]
    return frozenset(date.fromisoformat(d) for d in rows)


US = Market(
    code="US",
    language="en-US",
    currency="USD",
    minor_per_major=100,
    round_to_minor=100,
    call_start=time(8, 0),
    call_end=time(21, 0),
    call_days=frozenset(range(7)),
    holidays=frozenset(),
    max_calls_per_7_days=7,
    quiet_days_after_conversation=7,
    max_reminders_per_day=None,
    window_waived_after_dpd=None,
    debt_collector_disclosure=True,
    calls_as_creditor=False,
    rule_sources=(
        "12 CFR 1006.6(b)(1)(i): before 8am or after 9pm local is inconvenient",
        "12 CFR 1006.14(b)(2): over 7 calls in 7 days, or within 7 days after a conversation",
        "12 CFR 1006.18(e): debt collector disclosure",
    ),
    min_instalment_minor=25_00,
    min_hardship_instalment_minor=10_00,
    max_plan_months=6,
    max_hardship_months=12,
    promise_window_days=14,
)

ID = Market(
    code="ID",
    language="id-ID",
    currency="IDR",
    minor_per_major=1,
    round_to_minor=1_000,
    call_start=time(8, 0),
    call_end=time(20, 0),
    call_days=frozenset(range(6)),  # Monday to Saturday
    holidays=_holidays("ID"),
    max_calls_per_7_days=None,
    quiet_days_after_conversation=None,
    max_reminders_per_day=None,
    window_waived_after_dpd=None,
    debt_collector_disclosure=False,
    calls_as_creditor=False,
    rule_sources=(
        "POJK 22/2023 (OJK FAQ Q9): Mon-Sat, not on national holidays, 08.00-20.00 local time",
    ),
    min_instalment_minor=100_000,
    min_hardship_instalment_minor=50_000,
    max_plan_months=6,
    max_hardship_months=12,
    promise_window_days=14,
)

PH = Market(
    code="PH",
    language="fil-PH",
    currency="PHP",
    minor_per_major=100,
    round_to_minor=100,
    call_start=time(6, 0),
    call_end=time(22, 0),
    call_days=frozenset(range(7)),
    holidays=frozenset(),
    max_calls_per_7_days=None,
    quiet_days_after_conversation=None,
    max_reminders_per_day=None,
    window_waived_after_dpd=15,
    debt_collector_disclosure=False,
    calls_as_creditor=False,
    rule_sources=(
        "SEC MC 18 s.2019: not before 6am or after 10pm, unless over 15 days past due or consent",
    ),
    min_instalment_minor=500_00,
    min_hardship_instalment_minor=200_00,
    max_plan_months=6,
    max_hardship_months=12,
    promise_window_days=14,
)

VN = Market(
    code="VN",
    language="vi-VN",
    currency="VND",
    minor_per_major=1,
    round_to_minor=1_000,
    call_start=time(7, 0),
    call_end=time(21, 0),
    call_days=frozenset(range(7)),  # the rule names hours only, no days or holidays
    holidays=frozenset(),
    max_calls_per_7_days=None,
    quiet_days_after_conversation=None,
    max_reminders_per_day=5,
    window_waived_after_dpd=None,
    debt_collector_disclosure=False,
    calls_as_creditor=True,
    rule_sources=(
        "Circular 43/2016/TT-NHNN Art. 7(2)(đ), as amended by Circular 18/2019/TT-NHNN "
        "(finance companies' consumer loans): reminders only from 7:00 to 21:00, at most 5 a "
        "day, no threats, never to people who do not owe the debt. Still in force in Dec 2026; "
        "the SBV is consulting on a replacement draft (letter 11757/NHNN-TD, 16 Dec 2026)",
        "Law on Investment 2020 Art. 6(1)(h): debt-collection services are a banned business "
        "from 1 Jan 2021, so the lender calls its own borrowers",
    ),
    min_instalment_minor=500_000,
    min_hardship_instalment_minor=200_000,
    max_plan_months=6,
    max_hardship_months=12,
    promise_window_days=14,
)

MARKETS: dict[str, Market] = {m.code: m for m in (US, ID, PH, VN)}


def fmt_money(amount_minor: int, market: Market) -> str:
    """Written form, as the agent should say it."""
    if market.currency == "IDR":
        return f"Rp {amount_minor:,}".replace(",", ".")
    if market.currency == "VND":
        return f"{amount_minor:,} đồng".replace(",", ".")
    major, minor = divmod(amount_minor, market.minor_per_major)
    symbol = {"USD": "$", "PHP": "PHP "}[market.currency]
    if minor:
        return f"{symbol}{major:,}.{minor:02d}"
    return f"{symbol}{major:,}"
