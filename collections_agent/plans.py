"""Payment options and promise-to-pay checks. All money maths lives here, never in the LLM."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from .accounts import Account
from .markets import Market, fmt_money


@dataclass(frozen=True)
class PlanOption:
    kind: str  # "past_due" | "full" | "plan" | "hardship"
    months: int
    monthly_minor: int
    last_minor: int  # the last instalment absorbs rounding
    total_minor: int

    def amounts(self) -> set[int]:
        return {self.monthly_minor, self.last_minor, self.total_minor}

    def describe(self, market: Market) -> str:
        if self.months == 1:
            label = "the past-due amount" if self.kind == "past_due" else "the full balance"
            return f"pay {label}, {fmt_money(self.total_minor, market)}, now"
        tail = (
            ""
            if self.last_minor == self.monthly_minor
            else f" (last payment {fmt_money(self.last_minor, market)})"
        )
        prefix = "hardship plan: " if self.kind == "hardship" else ""
        return (
            f"{prefix}{self.months} monthly payments of "
            f"{fmt_money(self.monthly_minor, market)}{tail}"
        )


def _ceil_to(value: int, step: int) -> int:
    return -(-value // step) * step


def _plan(kind: str, balance: int, months: int, market: Market) -> PlanOption:
    monthly = _ceil_to(_ceil_div(balance, months), market.round_to_minor)
    last = balance - monthly * (months - 1)
    return PlanOption(kind, months, monthly, last, balance)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def payment_options(account: Account, market: Market, hardship: bool = False) -> list[PlanOption]:
    bal = account.balance_minor
    options = [
        PlanOption("past_due", 1, account.past_due_minor, account.past_due_minor, account.past_due_minor),
        PlanOption("full", 1, bal, bal, bal),
    ]
    kind, floor, max_months = (
        ("hardship", market.min_hardship_instalment_minor, market.max_hardship_months)
        if hardship
        else ("plan", market.min_instalment_minor, market.max_plan_months)
    )
    month_choices = (3, 6, 9, 12) if hardship else (2, 3, 4, 6)
    for months in month_choices:
        if months > max_months:
            continue
        opt = _plan(kind, bal, months, market)
        # every payment, the smaller last one included, must meet the floor
        if opt.last_minor >= floor and opt.last_minor > 0:
            options.append(opt)
    return options


@dataclass
class PromiseCheck:
    ok: bool
    reason: str


def check_promise(
    amount_minor: int,
    pay_date: date,
    today: date,
    options: list[PlanOption],
    market: Market,
) -> PromiseCheck:
    """A promise must match a first payment we offered and fall inside the promise window."""
    if pay_date < today:
        return PromiseCheck(False, "the date is in the past")
    latest = today + timedelta(days=market.promise_window_days)
    if pay_date > latest:
        return PromiseCheck(
            False, f"the first payment must be on or before {latest.isoformat()}"
        )
    first_payments = {o.monthly_minor for o in options}
    if amount_minor not in first_payments:
        offered = ", ".join(sorted({fmt_money(a, market) for a in first_payments}))
        return PromiseCheck(False, f"amount must match an offered option ({offered})")
    return PromiseCheck(True, "ok")
