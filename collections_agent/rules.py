"""May we call this person now? Plain code, never the LLM.

The dialer asks `can_call` before every attempt. Every reason that blocks a call is
returned, so the log shows all of them, not just the first.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .accounts import Account, Contact
from .markets import Market


@dataclass
class Decision:
    allowed: bool
    reasons: list[str]
    local_times: dict[str, str]  # time zone -> local time checked

    def summary(self) -> str:
        return "allowed" if self.allowed else "blocked: " + "; ".join(self.reasons)


def can_call(
    account: Account, market: Market, now_utc: datetime, history: list[Contact]
) -> Decision:
    reasons: list[str] = []
    local_times: dict[str, str] = {}

    if not account.consent_to_call:
        reasons.append("no recorded consent to call this number")
    if account.cease_requested:
        reasons.append("borrower asked us to stop calling")
    if account.dispute_open:
        reasons.append("dispute open: collection paused until verification is sent")

    window_applies = not (
        market.window_waived_after_dpd is not None
        and account.days_past_due > market.window_waived_after_dpd
    )
    # When we are unsure where the borrower is, the call must be allowed in every
    # time zone we have for them.
    for tz in account.timezones:
        local = now_utc.astimezone(ZoneInfo(tz))
        local_times[tz] = local.strftime("%a %Y-%m-%d %H:%M")
        if local.weekday() not in market.call_days:
            reasons.append(f"{local.strftime('%A')} is not a calling day in {tz}")
        if local.date() in market.holidays:
            reasons.append(f"{local.date()} is a public holiday ({tz})")
        if window_applies and not (market.call_start <= local.time() < market.call_end):
            reasons.append(
                f"{local.strftime('%H:%M')} in {tz} is outside "
                f"{market.call_start.strftime('%H:%M')}-{market.call_end.strftime('%H:%M')}"
            )

    week_ago = now_utc - timedelta(days=7)
    if market.max_calls_per_7_days is not None:
        attempts = [c for c in history if c.kind == "attempt" and week_ago < c.at <= now_utc]
        if len(attempts) >= market.max_calls_per_7_days:
            reasons.append(
                f"{len(attempts)} calls in the last 7 days (limit {market.max_calls_per_7_days})"
            )
    if market.max_reminders_per_day is not None:
        # "per day" is the borrower's calendar day, in every time zone we have for them
        for tz in account.timezones:
            zone = ZoneInfo(tz)
            today = now_utc.astimezone(zone).date()
            dials = [
                c for c in history
                if c.kind == "attempt" and c.at <= now_utc and c.at.astimezone(zone).date() == today
            ]
            if len(dials) >= market.max_reminders_per_day:
                reasons.append(
                    f"{len(dials)} calls today in {tz} (limit {market.max_reminders_per_day} a day)"
                )
    if market.quiet_days_after_conversation is not None:
        quiet_from = now_utc - timedelta(days=market.quiet_days_after_conversation)
        talks = [c for c in history if c.kind == "conversation" and quiet_from < c.at <= now_utc]
        if talks:
            last = max(c.at for c in talks)
            reasons.append(
                f"spoke with the borrower on {last.date()}, within "
                f"{market.quiet_days_after_conversation} days"
            )

    return Decision(allowed=not reasons, reasons=reasons, local_times=local_times)
