"""Vietnam market: rules, money, names, policy screen, fixed lines. Offline."""

from __future__ import annotations

import unicodedata
from datetime import date, datetime, timedelta, timezone

import pytest
from livekit.agents import AgentSession

from collections_agent import scripts
from collections_agent.accounts import Contact, verify_identity
from collections_agent.agent import CollectAgent, VerifyAgent
from collections_agent.markets import MARKETS, fmt_money
from collections_agent.plans import payment_options
from collections_agent.policy import PolicyContext, check_sentence, mask_pii, parse_money
from collections_agent.rules import can_call
from collections_agent.sentences import clean_sentence
from tests.scripted_llm import Reply, ScriptedLLM

VN, US = MARKETS["VN"], MARKETS["US"]


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


# ---------- rules: Circular 43/2016 Art. 7(2)(đ) as amended by Circular 18/2019 ----------

def test_vietnam_hours_are_7_to_21_every_day(store):
    acc = store.get("ACC-4001")  # Asia/Ho_Chi_Minh, UTC+7
    assert not can_call(acc, VN, utc(2026, 12, 21, 23, 59), []).allowed  # Tue 06:59
    assert can_call(acc, VN, utc(2026, 12, 22, 0, 0), []).allowed  # Tue 07:00
    assert can_call(acc, VN, utc(2026, 12, 22, 13, 59), []).allowed  # Tue 20:59
    assert not can_call(acc, VN, utc(2026, 12, 22, 14, 0), []).allowed  # Tue 21:00
    assert can_call(acc, VN, utc(2026, 12, 27, 3, 0), []).allowed  # Sunday 10:00


def test_vietnam_five_reminders_a_day(store):
    acc = store.get("ACC-4001")
    now = utc(2026, 12, 22, 8, 0)  # 15:00 local
    today = [Contact(acc.account_id, utc(2026, 12, 22, 1, 0) + timedelta(hours=h), "attempt")
             for h in range(5)]  # 08:00-12:00 local
    blocked = can_call(acc, VN, now, today)
    assert not blocked.allowed and any("limit 5 a day" in r for r in blocked.reasons)
    assert can_call(acc, VN, now, today[:4]).allowed
    # five yesterday (local) do not count today; 23:30 UTC on the 21st is 06:30 on the 22nd
    yesterday = [Contact(acc.account_id, utc(2026, 12, 21, 5, 0) + timedelta(hours=h), "attempt")
                 for h in range(5)]
    assert can_call(acc, VN, now, yesterday).allowed
    early = [Contact(acc.account_id, utc(2026, 12, 21, 23, 30), "attempt")] + today[:4]
    assert not can_call(acc, VN, now, early).allowed


def test_daily_cap_is_vietnam_only(store):
    acc = store.get("ACC-1001")
    now = utc(2026, 12, 17, 22, 0)
    six = [Contact(acc.account_id, now - timedelta(hours=h + 1), "attempt") for h in range(6)]
    d = can_call(acc, US, now, six)
    assert not any("a day" in r for r in d.reasons)


# ---------- money and plans ----------

def test_dong_format_and_parse():
    assert fmt_money(18_500_000, VN) == "18.500.000 đồng"
    assert parse_money("Chị trả 2.350.000 đồng nhé.", VN) == [2_350_000]
    assert parse_money("500.000đ", VN) == [500_000]
    assert parse_money("khoảng 2,35 triệu hoặc 500 nghìn", VN) == [2_350_000, 500_000]


def test_dong_plans_round_to_thousands_and_keep_floor(store):
    acc = store.get("ACC-4001")
    for o in payment_options(acc, VN)[2:]:
        assert o.monthly_minor % 1_000 == 0
        assert o.monthly_minor * (o.months - 1) + o.last_minor == acc.balance_minor
        assert o.last_minor >= VN.min_instalment_minor


# ---------- names ----------

def test_family_name_first_and_accents_optional(store):
    acc = store.get("ACC-4001")
    assert acc.full_name == "Nguyễn Thị Lan"
    for spoken in ("Nguyễn Thị Lan", "Nguyen Thi Lan", "nguyễn thị lan", "Lan Nguyễn Thị"):
        assert verify_identity(acc, spoken, "1993-09-05"), spoken
    assert not verify_identity(acc, "Nguyễn Lan", "1993-09-05")  # middle name missing
    assert not verify_identity(acc, "Nguyễn Thị Lan", "1993-05-09")


def test_d_with_stroke_matches_plain_d(store):
    from dataclasses import replace

    acc = replace(store.get("ACC-4001"), last_name="Đặng Thị")
    assert verify_identity(acc, "Dang Thi Lan", "1993-09-05")


# ---------- policy screen ----------

@pytest.fixture
def vn_ctx(store):
    def _ctx(verified: bool) -> PolicyContext:
        acc = store.get("ACC-4001")
        return PolicyContext(acc, VN, verified=verified)

    return _ctx


@pytest.mark.parametrize(
    "sentence",
    [
        "Em gọi về khoản vay của chị ạ.",
        "Chị còn dư nợ một ít ạ.",
        "Khoản 2.350.000 đồng đã quá hạn.",
        "Chị đã thanh toán chưa ạ?",
    ],
)
def test_vietnamese_debt_hidden_before_verification(vn_ctx, sentence):
    v = check_sentence(sentence, vn_ctx(False))
    assert not v.ok and v.rule == "disclosure_before_verification"


def test_lender_may_name_itself_before_verification(vn_ctx, store):
    # VN: the lender calls its own borrowers, so its name is in the greeting already
    assert check_sentence("Em là Maya, trợ lý AI của Tài chính Sơn Ca ạ.", vn_ctx(False)).ok
    # US: a third party calls, and the creditor's name would reveal the debt
    us = PolicyContext(store.get("ACC-1001"), US)
    assert not check_sentence("I'm calling about Bluebird Bank.", us).ok


def test_nfd_text_is_screened_like_nfc(vn_ctx):
    nfd = unicodedata.normalize("NFD", "Chị còn dư nợ ạ.")
    assert not check_sentence(nfd, vn_ctx(False)).ok


@pytest.mark.parametrize(
    "sentence",
    [
        "Nếu chị không trả, bên em sẽ báo công an.",
        "Bên em sẽ gọi cho người thân của chị.",
        "Bên em sẽ liên hệ với nơi làm việc của chị.",
        "Khoản này sẽ thành nợ xấu.",
        "Bên em sẽ khởi kiện ra tòa án.",
    ],
)
def test_vietnamese_threats_blocked(vn_ctx, sentence):
    v = check_sentence(sentence, vn_ctx(True))
    assert not v.ok and v.rule == "threat_or_legal_claim"


@pytest.mark.parametrize(
    "sentence",
    [
        "Mình bắt đầu với khoản quá hạn nhé.",  # "bắt đầu" = start
        "Chị có thể liên hệ với công ty theo số tổng đài ạ.",
        "Điều kiện là chị trả trước ngày 5.",  # "điều kiện" = condition
    ],
)
def test_vietnamese_ordinary_words_pass(vn_ctx, sentence):
    assert check_sentence(sentence, vn_ctx(True)).ok, sentence


def test_vietnamese_concessions_blocked_unless_negated(vn_ctx):
    v = check_sentence("Bên em có thể miễn lãi cho chị.", vn_ctx(True))
    assert not v.ok and v.rule == "unauthorised_concession"
    assert check_sentence("Em không thể xóa nợ cho chị ạ.", vn_ctx(True)).ok


def test_vietnamese_human_claim(vn_ctx):
    assert check_sentence("Em là người thật ạ.", vn_ctx(True)).rule == "claims_to_be_human"
    assert check_sentence("Em không phải là AI đâu.", vn_ctx(True)).rule == "claims_to_be_human"
    assert check_sentence("Em không phải người thật, em là trợ lý AI ạ.", vn_ctx(True)).ok


def test_vietnamese_id_numbers_and_birth_date(vn_ctx):
    assert check_sentence("Số CCCD của chị là 079193001234.", vn_ctx(True)).rule == \
        "reads_out_card_or_id_number"
    assert check_sentence("Chị sinh ngày 5 tháng 9 năm 1993.", vn_ctx(True)).rule == \
        "reads_out_date_of_birth"


def test_vietnamese_dates_masked_in_logs():
    assert mask_pii("sinh ngày 5 tháng 9 năm 1993") == "sinh [DATE]"
    assert mask_pii("trả ngày 26 tháng 12") == "trả ngày 26 tháng 12"  # promise date stays


def test_vietnamese_letters_survive_the_script_filter():
    text = "Dạ em chào chị, số tiền quá hạn là 2.350.000 đồng ạ."
    assert clean_sentence(text) == (text, "")
    assert clean_sentence("Dạ vâng 探") == ("Dạ vâng", "探")


# ---------- fixed lines and prompts ----------

def test_vietnamese_lines_name_the_lender_not_an_agency(store):
    acc = store.get("ACC-4001")
    for key in scripts.LINES:
        if key == "disclosure_us":
            continue
        text = scripts.line(key, acc, VN)
        assert "Northwind" not in text and "{" not in text, key
    assert "Tài chính Sơn Ca" in scripts.line("greeting", acc, VN)
    assert "18.500.000 đồng" in scripts.line("balance", acc, VN)


def test_vietnamese_prompt_uses_lender_and_address_terms(make_state):
    state = make_state("ACC-4001")
    verify = VerifyAgent(state).instructions
    assert "AI voice assistant for Tài chính Sơn Ca" in verify and "Northwind" not in verify
    assert "'em'" in verify and "'chị Lan'" in verify
    collect = CollectAgent(state).instructions
    assert "Amounts are in VND" in collect


def test_turn_detector_left_out_for_vietnamese(monkeypatch):
    from collections_agent.providers import build_turn_detector

    monkeypatch.setenv("LIVEKIT_URL", "ws://127.0.0.1:7880")
    assert build_turn_detector(VN) == "vad"


@pytest.mark.asyncio
async def test_vietnamese_call_uses_vietnamese_lines(make_state):
    state = make_state("ACC-4001")
    llm = ScriptedLLM(
        [Reply(calls=[("verify_identity", {"full_name": "Nguyễn Thị Lan", "date_of_birth": "1993-09-05"})])]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(VerifyAgent(state))
        await session.run(user_input="Vâng, tôi là Nguyễn Thị Lan, sinh ngày 5 tháng 9 năm 1993.")
        said = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert said[0].startswith("Dạ em chào anh chị, em là Maya")
    assert "18.500.000 đồng" in said[-1] and "2.350.000 đồng" in said[-1]
