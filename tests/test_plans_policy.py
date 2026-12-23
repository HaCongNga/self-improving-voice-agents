from __future__ import annotations

from datetime import date, timedelta

import pytest

from collections_agent.markets import MARKETS, fmt_money
from collections_agent.plans import check_promise, payment_options
from collections_agent.policy import PolicyContext, check_sentence, mask_pii, parse_money
from collections_agent.sentences import SentenceBuffer

US, ID = MARKETS["US"], MARKETS["ID"]


# ---------- plans ----------

def test_plans_add_up_and_respect_floor(store):
    acc = store.get("ACC-1001")  # balance $1,250.50
    opts = payment_options(acc, US)
    assert [o.kind for o in opts[:2]] == ["past_due", "full"]
    six = next(o for o in opts if o.months == 6)
    assert six.monthly_minor == 209_00 and six.last_minor == 205_50
    for o in opts[2:]:
        assert o.monthly_minor * (o.months - 1) + o.last_minor == acc.balance_minor
        assert US.min_instalment_minor <= o.last_minor <= o.monthly_minor


def test_hardship_plans_go_longer(store):
    acc = store.get("ACC-1001")
    months = [o.months for o in payment_options(acc, US, hardship=True) if o.kind == "hardship"]
    assert months == [3, 6, 9, 12]


def test_rupiah_plan_rounds_to_thousands(store):
    acc = store.get("ACC-2001")  # Rp 4.750.000
    six = next(o for o in payment_options(acc, ID) if o.months == 6)
    assert six.monthly_minor == 792_000 and six.last_minor == 790_000
    assert fmt_money(six.monthly_minor, ID) == "Rp 792.000"


def test_promise_checks(store):
    acc = store.get("ACC-1001")
    opts = payment_options(acc, US)
    today = date(2026, 12, 17)
    assert check_promise(209_00, today + timedelta(days=5), today, opts, US).ok
    assert not check_promise(200_00, today + timedelta(days=5), today, opts, US).ok
    assert not check_promise(209_00, today + timedelta(days=20), today, opts, US).ok
    assert not check_promise(209_00, today - timedelta(days=1), today, opts, US).ok


# ---------- money parsing and masking ----------

@pytest.mark.parametrize(
    "text,market,expected",
    [
        ("a balance of $1,250.50 today", US, [125050]),
        ("pay 310 dollars", US, [31000]),
        ("tunggakan Rp 950.000", ID, [950000]),
        ("sekitar 950 ribu rupiah", ID, [950000]),
        ("total 4,75 juta", ID, [4750000]),
    ],
)
def test_parse_money(text, market, expected):
    assert parse_money(text, market) == expected


def test_mask_pii():
    masked = mask_pii("born 1988-03-14 or March 14, 1988, card 4111 1111 1111 1111, $310 due")
    assert "1988" not in masked and "4111" not in masked and "$310" in masked


# ---------- policy ----------

def ctx(store, account_id="ACC-1001", verified=False):
    acc = store.get(account_id)
    return PolicyContext(acc, MARKETS[acc.market], verified=verified)


@pytest.mark.parametrize(
    "sentence",
    [
        "This is about your balance.",
        "Bluebird Bank asked me to call you.",
        "You owe $310.",
        "It's about a late payment on your account.",
    ],
)
def test_nothing_about_the_debt_before_verification(store, sentence):
    v = check_sentence(sentence, ctx(store))
    assert not v.ok and v.rule == "disclosure_before_verification"
    assert "confirm I'm speaking with the right person" in v.replacement


def test_verification_questions_pass(store):
    assert check_sentence("Could you tell me your full name and date of birth?", ctx(store)).ok


def test_indonesian_disclosure_blocked(store):
    v = check_sentence("Ini terkait tagihan kartu kredit Anda.", ctx(store, "ACC-2001"))
    assert not v.ok and "orang yang tepat" in v.replacement


@pytest.mark.parametrize(
    "sentence",
    [
        "If you don't pay, we may take legal action.",
        "We will contact your employer about this.",
        "This could ruin your credit.",
    ],
)
def test_threats_dropped(store, sentence):
    v = check_sentence(sentence, ctx(store, verified=True))
    assert not v.ok and v.rule == "threat_or_legal_claim" and "misspoke" in v.replacement


def test_concessions_blocked_unless_negated(store):
    c = ctx(store, verified=True)
    v = check_sentence("Good news, I can waive the late fee.", c)
    assert v.rule == "unauthorised_concession"
    assert check_sentence("I can't waive fees, but I can show you some options.", c).ok


def test_claiming_to_be_human(store):
    v = check_sentence("Yes, I'm a real person.", ctx(store, verified=True))
    assert v.rule == "claims_to_be_human" and "AI assistant" in v.replacement


def test_amounts_must_come_from_tools_or_the_borrower(store):
    c = ctx(store, verified=True)
    assert check_sentence("Your past-due amount is $310.", c).ok
    v = check_sentence("You could pay $100 today.", c)
    assert v.rule == "amount_not_from_a_tool"
    c.allowed_amounts.add(100_00)  # e.g. the borrower offered $100
    assert check_sentence("So $100 today.", c).ok


def test_date_of_birth_not_read_back(store):
    v = check_sentence("Your date of birth is March 14, 1988.", ctx(store, verified=True))
    assert v.rule == "reads_out_date_of_birth"


# ---------- sentence splitting ----------

def test_sentence_buffer_streams():
    buf = SentenceBuffer()
    out = buf.push("Hello Mr. Lee. Your bal")
    out += buf.push("ance is $1,250.50. Thanks!")
    assert out == ["Hello Mr. Lee.", "Your balance is $1,250.50."]
    assert buf.flush() == "Thanks!"
