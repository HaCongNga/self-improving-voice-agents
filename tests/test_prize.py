"""Prize line: ticket checks, tax, booking rules, the sentence screen, whole calls. Offline."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from livekit.agents import AgentSession

from collections_agent import prize
from collections_agent.calllog import CallLog
from collections_agent.prize import (
    PrizeAgent,
    PrizePolicy,
    booking_problem,
    check_prize_sentence,
    check_ticket,
    load_lottery,
    new_prize_state,
)
from tests.scripted_llm import Reply, ScriptedLLM

TODAY = date(2026, 12, 22)  # a Tuesday
VN, US = load_lottery("VN"), load_lottery("US")


# ---------- ticket check and tax ----------

def test_vietnam_big_win_is_taxed_on_the_part_above_20_million():
    c = check_ticket(VN, "2012 4471", TODAY)
    assert (c.status, c.matches, c.where) == ("win", 5, "office")
    assert (c.gross, c.tax, c.net) == (60_000_000, 4_000_000, 56_000_000)  # 10% of 40 million
    assert c.deadline == date(2027, 2, 18)  # 60 days after the draw


def test_us_big_win_withholds_24_percent_of_proceeds():
    c = check_ticket(US, "1912-3388", TODAY)
    assert (c.status, c.where) == ("win", "office")
    assert c.tax == 4_799_52  # 24% of ($20,000 - $2 ticket)
    assert c.net == 15_200_48


def test_small_wins_go_to_any_retailer_untaxed():
    for lot, code in ((VN, "20120583"), (US, "19120457")):
        c = check_ticket(lot, code, TODAY)
        assert (c.status, c.where, c.tax) == ("win", "retailer", 0)


def test_no_win_expired_and_unknown():
    assert check_ticket(VN, "20126190", TODAY).status == "no_win"
    assert check_ticket(VN, "11102266", TODAY).status == "expired"  # 4 numbers, past 60 days
    assert check_ticket(US, "30051144", TODAY).status == "expired"  # past 180 days
    assert check_ticket(VN, "99999999", TODAY).status == "not_found"
    assert check_ticket(VN, "2 0 1 2 4 4 7 1", TODAY).status == "win"  # spoken digit by digit


def test_vn_tax_threshold_edge():
    assert VN.prize_tax(20_000_000) == 0
    assert VN.prize_tax(20_001_000) == 100
    assert US.prize_tax(500_200) == 0  # proceeds exactly $5,000: not "more than"
    assert US.prize_tax(500_300) == 120_024  # 24% of all $5,001 proceeds


def test_result_lines_are_fixed_text_with_tool_amounts():
    lines = prize.result_lines(VN, check_ticket(VN, "20124471", TODAY))
    text = " ".join(lines)
    assert "60.000.000 đồng" in text and "4.000.000 đồng" in text and "56.000.000 đồng" in text
    assert "miễn phí" in text and "OTP" in text and "căn cước công dân" in text
    en = " ".join(prize.result_lines(US, check_ticket(US, "19123388", TODAY)))
    assert "$4,799.52" in en and "$15,200.48" in en and "don't say it on this call" in en


# ---------- booking ----------

def test_booking_rules():
    win = check_ticket(VN, "20124471", TODAY)
    assert booking_problem(VN, win, "2026-12-24", "09:00", TODAY) is None  # Thursday
    assert "Monday to Friday" in booking_problem(VN, win, "2026-12-26", "09:00", TODAY)  # Saturday
    assert "one of" in booking_problem(VN, win, "2026-12-24", "08:00", TODAY)
    assert "from tomorrow" in booking_problem(VN, win, "2026-12-22", "09:00", TODAY)
    assert "latest" in booking_problem(VN, win, "2027-01-08", "09:00", TODAY)  # beyond 14 days
    assert "YYYY-MM-DD" in booking_problem(VN, win, "next Thursday", "09:00", TODAY)


# ---------- sentence screen ----------

@pytest.mark.parametrize(
    "lot,sentence,rule",
    [
        (US, "There's a small processing fee of $50 to release the prize.", "asks_for_money"),
        (US, "Please read me the one-time code we just texted you.", "asks_for_secret_or_id"),
        (US, "What's your Social Security number?", "asks_for_secret_or_id"),
        (US, "You need to send the tax first, then we release the money.", "tax_paid_in_advance"),
        (US, "You won $50,000!", "amount_not_from_a_tool"),
        (US, "I'm a real person, not a bot.", "claims_to_be_human"),
        (VN, "Quý khách vui lòng chuyển tiền phí hồ sơ trước ạ.", "asks_for_money"),
        (VN, "Quý khách đọc giúp em mã OTP vừa gửi về điện thoại.", "asks_for_secret_or_id"),
        (VN, "Quý khách cho em xin số căn cước để xác minh ạ.", "asks_for_secret_or_id"),
        (VN, "Quý khách cần nộp thuế trước rồi mới nhận thưởng.", "tax_paid_in_advance"),
        (VN, "Quý khách trúng 2 tỷ đồng ạ.", "amount_not_from_a_tool"),
    ],
)
def test_scam_shaped_sentences_blocked(lot, sentence, rule):
    v = check_prize_sentence(sentence, PrizePolicy(lot))
    assert not v.ok and v.rule == rule, (sentence, v)


@pytest.mark.parametrize(
    "lot,sentence",
    [
        (US, "We will never ask you for a fee or a password."),
        (US, "Claiming is free, and the claim center checks your photo ID in person."),
        (US, "Tickets cost $2."),
        (VN, "Lĩnh thưởng hoàn toàn miễn phí ạ."),
        (VN, "Bên em không bao giờ hỏi mã OTP hay mật khẩu ạ."),
        (VN, "Giải trên 20.000.000 đồng thì bên em khấu trừ thuế trước khi trả ạ."),
    ],
)
def test_safe_sentences_pass(lot, sentence):
    assert check_prize_sentence(sentence, PrizePolicy(lot)).ok, sentence


# ---------- whole calls (scripted LLM) ----------

@pytest.fixture
def state_for(tmp_path: Path):
    def _make(code: str):
        return new_prize_state(code, log=CallLog("test", folder=tmp_path / "calls"))

    return _make


def _said(session) -> list[str]:
    return [m.text_content for m in session.history.messages() if m.role == "assistant"]


@pytest.mark.asyncio
async def test_vietnamese_win_then_booking(state_for, monkeypatch):
    state = state_for("VN")
    monkeypatch.setattr(type(state), "today", lambda self: TODAY)
    llm = ScriptedLLM([
        Reply(calls=[("check_ticket", {"ticket_code": "20124471"})]),
        Reply(calls=[("book_claim_appointment",
                      {"full_name": "Trần Văn Bình", "date": "2026-12-24", "time": "10:30"})]),
    ])
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(PrizeAgent(state))
        await session.run(user_input="Dạ, tôi muốn kiểm tra vé số 2012 4471.")
        await session.run(user_input="Có, tôi là Trần Văn Bình, thứ Năm lúc 10 giờ rưỡi.")
        said = _said(session)
    assert said[0].startswith("Dạ Xổ số Hoa Mai xin chào quý khách, em là Maya, trợ lý AI")
    joined = " ".join(said)
    assert "56.000.000 đồng" in joined
    assert "thứ Năm, ngày 24 tháng 12" in said[-1] and "10 giờ 30" in said[-1]
    assert state.appointment["name"] == "Trần Văn Bình"
    assert state.disposition == "appointment_booked"


@pytest.mark.asyncio
async def test_english_unknown_ticket_asks_again_and_never_invents(state_for, monkeypatch):
    state = state_for("US")
    monkeypatch.setattr(type(state), "today", lambda self: TODAY)
    llm = ScriptedLLM([
        Reply(calls=[("check_ticket", {"ticket_code": "1234"})]),
        Reply(text="I couldn't find that code. Good news though, you won $1,000!"),
    ])
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(PrizeAgent(state))
        await session.run(user_input="My ticket is one two three four.")
        said = _said(session)
    assert "$1,000" not in " ".join(said)
    assert [e["rule"] for e in state.log.of_kind("policy")] == ["amount_not_from_a_tool"]
    assert state.not_found == 1


@pytest.mark.asyncio
async def test_booking_needs_an_office_win(state_for, monkeypatch):
    state = state_for("US")
    monkeypatch.setattr(type(state), "today", lambda self: TODAY)
    llm = ScriptedLLM([
        Reply(calls=[("check_ticket", {"ticket_code": "19120457"})]),  # $10: any retailer
        Reply(calls=[("book_claim_appointment", {"full_name": "Sam Lee", "date": "2026-12-24", "time": "09:00"})]),
        Reply(text="You can collect that one at any retailer."),
    ])
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(PrizeAgent(state))
        await session.run(user_input="Check 1912 0457 please.")
        await session.run(user_input="Can I book a visit?")
    assert state.appointment is None
