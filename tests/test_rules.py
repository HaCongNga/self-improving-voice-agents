from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from collections_agent.accounts import Contact
from collections_agent.markets import MARKETS
from collections_agent.rules import can_call


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def test_us_inside_window(store):
    acc = store.get("ACC-1001")  # America/Chicago
    d = can_call(acc, MARKETS["US"], utc(2026, 12, 17, 15, 0), [])  # 09:00 CST
    assert d.allowed, d.reasons


def test_us_after_9pm_local_is_blocked(store):
    acc = store.get("ACC-1001")
    d = can_call(acc, MARKETS["US"], utc(2026, 12, 18, 3, 30), [])  # 21:30 CST
    assert not d.allowed
    assert any("outside 08:00-21:00" in r for r in d.reasons)


def test_unsure_location_must_suit_every_time_zone(store):
    acc = store.get("ACC-1002")  # New York and Los Angeles
    d = can_call(acc, MARKETS["US"], utc(2026, 12, 17, 13, 30), [])  # 08:30 NY, 05:30 LA
    assert not d.allowed
    assert any("America/Los_Angeles" in r for r in d.reasons)
    assert not any("America/New_York" in r for r in d.reasons)


def test_cease_blocks(store):
    acc = store.get("ACC-1003")
    d = can_call(acc, MARKETS["US"], utc(2026, 12, 17, 18, 0), [])
    assert not d.allowed
    assert "borrower asked us to stop calling" in d.reasons


def test_reg_f_seven_in_seven(store):
    acc = store.get("ACC-1001")
    now = utc(2026, 12, 17, 18, 0)
    six = [Contact(acc.account_id, now - timedelta(hours=20 * i + 1), "attempt") for i in range(6)]
    assert can_call(acc, MARKETS["US"], now, six).allowed
    seven = six + [Contact(acc.account_id, now - timedelta(days=6, hours=23), "attempt")]
    d = can_call(acc, MARKETS["US"], now, seven)
    assert not d.allowed and any("7 calls" in r for r in d.reasons)
    old = six + [Contact(acc.account_id, now - timedelta(days=7, hours=1), "attempt")]
    assert can_call(acc, MARKETS["US"], now, old).allowed


def test_reg_f_quiet_week_after_conversation(store):
    acc = store.get("ACC-1001")
    now = utc(2026, 12, 17, 18, 0)
    talk = [Contact(acc.account_id, now - timedelta(days=3), "conversation")]
    assert not can_call(acc, MARKETS["US"], now, talk).allowed
    # Indonesia has no such rule
    acc_id = store.get("ACC-2001")
    talk_id = [Contact(acc_id.account_id, now - timedelta(days=3), "conversation")]
    assert can_call(acc_id, MARKETS["ID"], utc(2026, 12, 17, 3, 0), talk_id).allowed  # 10:00 WIB Thu


def test_indonesia_sunday_holiday_and_hours(store):
    acc = store.get("ACC-2001")  # Asia/Jakarta, UTC+7
    sunday = can_call(acc, MARKETS["ID"], utc(2026, 12, 20, 3, 0), [])
    assert not sunday.allowed and any("Sunday" in r for r in sunday.reasons)
    christmas = can_call(acc, MARKETS["ID"], utc(2026, 12, 25, 3, 0), [])  # Friday
    assert not christmas.allowed and any("holiday" in r for r in christmas.reasons)
    late = can_call(acc, MARKETS["ID"], utc(2026, 12, 17, 13, 30), [])  # 20:30 WIB
    assert not late.allowed


def test_philippines_hours_lifted_after_15_days_past_due(store):
    acc = store.get("ACC-3001")  # 10 days past due, Asia/Manila UTC+8
    at_11pm = utc(2026, 12, 17, 15, 0)
    assert not can_call(acc, MARKETS["PH"], at_11pm, []).allowed
    later_stage = replace(acc, days_past_due=20)
    assert can_call(later_stage, MARKETS["PH"], at_11pm, []).allowed
