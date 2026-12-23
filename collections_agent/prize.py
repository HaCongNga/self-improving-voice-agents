"""Prize line: a ticket holder calls a (made-up) lottery to check a ticket and book a claim.

The caller starts the call. That is the safe direction: an outbound "you have won, now
confirm who you are" call is how prize scams open, so this agent never calls anyone.

Same design as the collections calls: the LLM talks, code decides.
- check_ticket finds the ticket by the code under its barcode and works out the prize,
  the tax and the claim deadline in code (law where there is one, data/lottery.json).
- Results, tax and claim steps are fixed lines, never LLM text.
- Identity is checked in person at the claim office. On the phone the agent takes only a
  name for the booking: never an ID, bank, card or Social Security number.
- Every LLM sentence passes a screen that blocks fees, requests for secrets, tax "paid in
  advance", amounts no tool gave, and claims to be human.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from livekit.agents import AgentSession, ChatMessage, RunContext, ToolResult, function_tool

from . import scripts
from .agent import _STYLE, PolicyAgent, _calendar
from .calllog import CallLog
from .markets import MARKETS, Market, fmt_money
from .policy import CARD_OR_SSN, HUMAN_CLAIM, ID_NUMBER, NEGATION, _has, parse_money

DATA = Path(__file__).resolve().parent.parent / "data" / "lottery.json"
_I = re.IGNORECASE


# ---------- the lottery: data, ticket check, tax ----------


@dataclass(frozen=True)
class Lottery:
    market: Market
    company: str
    game: str
    timezone: str
    ticket_price_minor: int
    prize_by_matches: dict[int, int]
    retailer_limit_minor: int
    claim_days: int
    tax: dict[str, Any]
    office: str
    slots: tuple[str, ...]
    booking_window_days: int
    draws: dict[date, frozenset[int]]
    tickets: dict[str, dict[str, Any]]

    def prize_tax(self, gross: int) -> int:
        """Tax withheld from a prize, in minor units."""
        t = self.tax
        if t["kind"] == "excess_over_threshold":  # VN: 10% of the part above 20 million
            return max(0, gross - t["threshold_minor"]) * t["rate_pct"] // 100
        if t["kind"] == "proceeds_over_threshold":  # US: 24% of all proceeds above $5,000
            proceeds = gross - self.ticket_price_minor
            return round(proceeds * t["rate_pct"] / 100) if proceeds > t["threshold_minor"] else 0
        raise ValueError(t["kind"])

    def public_amounts(self) -> set[int]:
        """Amounts anyone may say: prize table, tax threshold, ticket price."""
        return set(self.prize_by_matches.values()) | {
            self.tax["threshold_minor"],
            self.ticket_price_minor,
        }


def load_lottery(code: str, path: Path = DATA) -> Lottery:
    raw = json.loads(path.read_text())
    cfg = raw["lotteries"][code]
    return Lottery(
        market=MARKETS[code],
        company=cfg["company"],
        game=cfg["game"],
        timezone=cfg["timezone"],
        ticket_price_minor=cfg["ticket_price_minor"],
        prize_by_matches={int(k): v for k, v in cfg["prize_by_matches"].items()},
        retailer_limit_minor=cfg["retailer_limit_minor"],
        claim_days=cfg["claim_days"],
        tax=cfg["tax"],
        office=cfg["office"],
        slots=tuple(cfg["slots"]),
        booking_window_days=cfg["booking_window_days"],
        draws={
            date.fromisoformat(d["date"]): frozenset(d["numbers"])
            for d in raw["draws"]
            if d["market"] == code
        },
        tickets={t["code"]: t for t in raw["tickets"] if t["market"] == code},
    )


@dataclass
class TicketCheck:
    status: Literal["win", "no_win", "expired", "not_found"]
    code: str
    draw: date | None = None
    matches: int = 0
    gross: int = 0
    tax: int = 0
    net: int = 0
    deadline: date | None = None
    where: Literal["office", "retailer", ""] = ""


def ticket_digits(spoken: str) -> str:
    """'2012-4471', '2 0 1 2 4 4 7 1' -> '20124471'."""
    return re.sub(r"\D", "", unicodedata.normalize("NFKC", spoken))


def check_ticket(lot: Lottery, code: str, today: date) -> TicketCheck:
    code = ticket_digits(code)
    t = lot.tickets.get(code)
    if t is None:
        return TicketCheck("not_found", code)
    draw = date.fromisoformat(t["draw"])
    matches = len(lot.draws[draw] & set(t["numbers"]))
    gross = lot.prize_by_matches.get(matches, 0)
    deadline = draw + timedelta(days=lot.claim_days)
    if gross == 0:
        return TicketCheck("no_win", code, draw, matches, deadline=deadline)
    if today > deadline:
        return TicketCheck("expired", code, draw, matches, gross, deadline=deadline)
    tax = lot.prize_tax(gross)
    where = "retailer" if gross <= lot.retailer_limit_minor else "office"
    return TicketCheck("win", code, draw, matches, gross, tax, gross - tax, deadline, where)


# ---------- fixed lines ----------

VI_WEEKDAYS = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"]


def say_date(d: date, lang: str, weekday: bool = False, year: bool = False) -> str:
    if lang == "vi":
        s = f"ngày {d.day} tháng {d.month}" + (f" năm {d.year}" if year else "")
        return f"{VI_WEEKDAYS[d.weekday()]}, {s}" if weekday else s
    s = f"{d.strftime('%B')} {d.day}" + (f", {d.year}" if year else "")
    return f"{d.strftime('%A')}, {s}" if weekday else s


def say_time(hhmm: str, lang: str) -> str:
    h, m = (int(x) for x in hhmm.split(":"))
    if lang == "vi":
        return f"{h} giờ" + (f" {m}" if m else "")
    return f"{(h - 1) % 12 + 1}:{m:02d} {'AM' if h < 12 else 'PM'}"


LINES: dict[str, dict[str, str]] = {
    "greeting": {
        "en": "Thank you for calling the {company} prize line. This is {agent}, an AI assistant, "
        "and this call is recorded. Do you have a ticket you'd like me to check?",
        "vi": "Dạ {company} xin chào quý khách, em là {agent}, trợ lý AI. Cuộc gọi này được ghi "
        "âm. Quý khách cần kiểm tra vé số phải không ạ?",
    },
    "win_office": {
        "en": "Congratulations! Our first check shows your ticket from the {draw} draw matches "
        "{matches} numbers, for a prize of {gross}. The win is final only after we check the "
        "original ticket at our claim center. Claiming is free: we will never ask you for a fee, "
        "a password, a PIN or a one-time code.",
        "vi": "Xin chúc mừng quý khách! Theo kiểm tra sơ bộ, vé kỳ quay {draw} của quý khách "
        "trùng {matches} số, trúng giải {gross}. Kết quả chỉ chính thức khi bên em kiểm tra vé "
        "gốc tại văn phòng trả thưởng. Lĩnh thưởng hoàn toàn miễn phí, và bên em không bao giờ "
        "hỏi mật khẩu, mã PIN, mã OTP hay yêu cầu quý khách chuyển tiền.",
    },
    "steps_office": {
        "en": "To claim, bring the original ticket, signed on the back and undamaged, and a "
        "government photo ID to the claim center by {deadline}. You'll also need your Social "
        "Security number for the tax form there; please don't say it on this call. {tax_line} "
        "Would you like me to book a claim appointment?",
        "vi": "Khi đến lĩnh thưởng, quý khách mang theo vé gốc còn nguyên vẹn và căn cước công "
        "dân, trước {deadline}. {tax_line} Quý khách có muốn em đặt lịch lĩnh thưởng không ạ?",
    },
    "tax_withheld": {
        "en": "For prizes over $5,000 we withhold 24% federal income tax: on this prize that is "
        "{tax}, so you would receive {net}, before any state tax.",
        "vi": "Theo luật, giải trên 20 triệu đồng chịu thuế thu nhập cá nhân 10% trên phần vượt "
        "20 triệu. Với giải này, thuế là {tax}, bên em khấu trừ trước khi trả, nên quý khách "
        "thực nhận {net}.",
    },
    "tax_none": {
        "en": "No federal tax is withheld on prizes of $5,000 or less, but the prize is still "
        "taxable income.",
        "vi": "Giải từ 20 triệu đồng trở xuống không phải nộp thuế thu nhập cá nhân.",
    },
    "win_retailer": {
        "en": "Congratulations! Our first check shows your ticket from the {draw} draw matches "
        "{matches} numbers, for a prize of {gross}. You can collect it free of charge at any "
        "{company} retailer with the original ticket, by {deadline}. Is there another ticket I "
        "can check for you?",
        "vi": "Xin chúc mừng quý khách! Theo kiểm tra sơ bộ, vé kỳ quay {draw} trùng {matches} "
        "số, trúng giải {gross}. Quý khách có thể lĩnh thưởng miễn phí tại bất kỳ đại lý nào của "
        "{company}, mang theo vé gốc, trước {deadline}. Quý khách có vé nào khác cần kiểm tra "
        "không ạ?",
    },
    "no_win": {
        "en": "I've checked your ticket from the {draw} draw: it did not win this time. Is there "
        "another ticket I can check?",
        "vi": "Dạ em đã kiểm tra vé kỳ quay {draw}: rất tiếc vé này chưa trúng thưởng. Quý khách "
        "có vé nào khác cần kiểm tra không ạ?",
    },
    "expired": {
        "en": "Your ticket from the {draw} draw matches {matches} numbers, but its claim deadline "
        "was {deadline}, so it can no longer be paid. I'm sorry. Is there anything else I can "
        "help with?",
        "vi": "Dạ vé kỳ quay {draw} trùng {matches} số, nhưng đã hết hạn lĩnh thưởng từ "
        "{deadline}, nên không thể trả thưởng nữa. Em rất tiếc. Quý khách cần em hỗ trợ gì thêm "
        "không ạ?",
    },
    "booked": {
        "en": "You're booked at the {office} on {date} at {time}, under the name {name}. Your "
        "booking code is {code}. Please bring the original ticket and your photo ID; our staff "
        "check both before paying. Is there anything else I can help with?",
        "vi": "Dạ em đã đặt lịch cho quý khách {name} lúc {time}, {date}, tại {office}. Mã đặt "
        "lịch là {code}. Quý khách nhớ mang vé gốc và căn cước công dân; nhân viên sẽ đối chiếu "
        "trước khi trả thưởng. Quý khách cần em hỗ trợ gì thêm không ạ?",
    },
    "scam_guard": {
        "en": "To be clear: claiming a prize is free. We never ask for fees, passwords, PINs or "
        "one-time codes.",
        "vi": "Dạ em xin nói rõ: lĩnh thưởng hoàn toàn miễn phí, bên em không bao giờ thu phí hay "
        "hỏi mật khẩu, mã PIN, mã OTP.",
    },
    "misspoke": {
        "en": "Sorry, I misspoke. What can I help you with?",
        "vi": "Dạ em xin lỗi, em nói nhầm. Em có thể giúp gì cho quý khách ạ?",
    },
    "amount_fallback": {
        "en": "Let me check the exact figures for you.",
        "vi": "Để em kiểm tra lại số tiền chính xác cho quý khách ạ.",
    },
    "ai_disclosure": {
        "en": "I'm an AI assistant for {company}. I can connect you with a person if you'd prefer.",
        "vi": "Dạ, em là trợ lý AI của {company}. Nếu quý khách muốn, em có thể kết nối với "
        "nhân viên ạ.",
    },
    "transfer": {
        "en": "Of course. I'm passing you to a team member now, with a short summary so you won't "
        "need to repeat yourself.",
        "vi": "Dạ vâng. Em chuyển máy cho nhân viên ngay, kèm tóm tắt cuộc gọi để quý khách không "
        "phải nói lại ạ.",
    },
}


def prize_line(key: str, lot: Lottery, **fields: Any) -> str:
    lang = scripts.lang_of(lot.market)
    return LINES[key][lang].format(agent=scripts.AGENT_NAME, company=lot.company, **fields)


def result_lines(lot: Lottery, chk: TicketCheck) -> list[str]:
    """What the agent says, word for word, after a ticket check."""
    lang = scripts.lang_of(lot.market)
    m = lot.market
    f = {
        "draw": say_date(chk.draw, lang) if chk.draw else "",
        "matches": chk.matches,
        "gross": fmt_money(chk.gross, m),
        "deadline": say_date(chk.deadline, lang, year=True) if chk.deadline else "",
    }
    if chk.status == "no_win":
        return [prize_line("no_win", lot, **f)]
    if chk.status == "expired":
        return [prize_line("expired", lot, **f)]
    if chk.where == "retailer":
        return [prize_line("win_retailer", lot, **f)]
    tax_line = (
        prize_line("tax_withheld", lot, tax=fmt_money(chk.tax, m), net=fmt_money(chk.net, m))
        if chk.tax
        else prize_line("tax_none", lot)
    )
    return [prize_line("win_office", lot, **f), prize_line("steps_office", lot, tax_line=tax_line, **f)]


# ---------- the sentence screen for this line ----------

FEES = {
    "en": r"\b(fees?|deposits?|wire|gift ?cards?|processing charges?|transfer (?:the )?(?:money|funds)|"
    r"send (?:us )?money)\b",
    "vi": r"\b(phí|lệ phí|đặt cọc|chuyển tiền|nộp tiền|thẻ cào)\b",
}
SECRETS = {
    "en": r"\b(OTP|one[- ]time (?:code|password)|PIN|passwords?|verification codes?|"
    r"bank account (?:number|details)|account numbers?|routing numbers?|card numbers?|"
    r"social security numbers?|SSN)\b",
    "vi": r"(mã OTP|\bOTP\b|mật khẩu|mã PIN|số tài khoản|số thẻ|mã xác thực|số căn cước|số CCCD)",
}
ADVANCE_TAX = {
    "en": r"\b(?:pay|send|transfer|wire)\b[^.?!]*\btax(?:es)?\b[^.?!]*\b(?:first|in advance|before|"
    r"up ?front)\b",
    "vi": r"(?:nộp|chuyển|đóng)[^.?!]*thuế[^.?!]*trước",
}
_FREE = re.compile(r"miễn phí|free of charge|for free|is free", _I)


@dataclass
class PrizePolicy:
    lottery: Lottery
    allowed_amounts: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.allowed_amounts |= self.lottery.public_amounts()


@dataclass
class Verdict:
    ok: bool
    rule: str | None = None
    replacement: str | None = None


def check_prize_sentence(sentence: str, ctx: PrizePolicy) -> Verdict:
    lot = ctx.lottery
    lang = scripts.lang_of(lot.market)
    sentence = unicodedata.normalize("NFC", sentence)

    def fixed(key: str) -> str:
        return prize_line(key, lot)

    if re.search(ADVANCE_TAX.get(lang, ADVANCE_TAX["en"]), sentence, _I) or re.search(
        ADVANCE_TAX["en"], sentence, _I
    ):
        return Verdict(False, "tax_paid_in_advance", fixed("scam_guard"))
    negated = _has(NEGATION, sentence, lang) or bool(re.search(r"\b(never|không bao giờ)\b", sentence, _I))
    no_free = _FREE.sub("", sentence)  # "claiming is free" is not about a fee
    if _has(FEES, no_free, lang) and not negated:
        return Verdict(False, "asks_for_money", fixed("scam_guard"))
    if _has(SECRETS, sentence, lang) and not negated:
        return Verdict(False, "asks_for_secret_or_id", fixed("scam_guard"))
    if _has(HUMAN_CLAIM, sentence, lang):
        return Verdict(False, "claims_to_be_human", fixed("ai_disclosure"))
    if re.search(CARD_OR_SSN, sentence) or (lang in ID_NUMBER and re.search(ID_NUMBER[lang], sentence)):
        return Verdict(False, "reads_out_card_or_id_number", fixed("misspoke"))
    unknown = [a for a in parse_money(sentence, lot.market) if a not in ctx.allowed_amounts]
    if unknown:
        return Verdict(False, "amount_not_from_a_tool", fixed("amount_fallback"))
    return Verdict(True)


# ---------- call state and agent ----------


@dataclass
class PrizeState:
    lottery: Lottery
    market: Market
    log: CallLog
    policy: PrizePolicy
    call_id: str
    checks: list[TicketCheck] = field(default_factory=list)
    not_found: int = 0
    appointment: dict[str, str] | None = None
    disposition: str | None = None
    policy_notes: list[str] = field(default_factory=list)
    reply_spoke: bool = False
    ending: bool = False
    goodbye_done: bool = False

    def today(self) -> date:
        return datetime.now(ZoneInfo(self.lottery.timezone)).date()

    @property
    def office_win(self) -> TicketCheck | None:
        return next((c for c in reversed(self.checks) if c.status == "win" and c.where == "office"), None)


def new_prize_state(code: str, log: CallLog | None = None, path: Path = DATA) -> PrizeState:
    lot = load_lottery(code, path)
    call_id = uuid.uuid4().hex[:8]
    return PrizeState(
        lottery=lot,
        market=lot.market,
        log=log or CallLog(call_id),
        policy=PrizePolicy(lot),
        call_id=call_id,
    )


def _language_rule(market: Market) -> str:
    if scripts.lang_of(market) == "vi":
        return (
            "Speak Vietnamese, in the polite register of a customer-service hotline: call yourself "
            "'em' and the caller 'quý khách'; use 'dạ' and 'ạ' where natural."
        )
    return "Speak plain, friendly English."


def instructions(state: PrizeState) -> str:
    lot = state.lottery
    return (
        f"You are {scripts.AGENT_NAME}, an AI voice assistant answering the prize line of "
        f"{lot.company}, a lottery company. The caller phoned in; you have already greeted them.\n"
        "- To check a ticket, ask for the 8-digit ticket code printed under the barcode, then "
        "call check_ticket. Never guess whether a ticket won: only check_ticket knows. The "
        "result is read to the caller automatically.\n"
        "- After a win that needs a claim appointment, if they want one, ask for their full "
        "name and a day and time, then call book_claim_appointment. Times: "
        f"{', '.join(lot.slots)}, Monday to Friday.\n"
        f"Calendar in the caller's time zone: {_calendar(state.today())}. Take dates from this "
        "calendar.\n"
        "- Never ask for or accept money, fees, bank details, card numbers, ID numbers, PINs, "
        "passwords or one-time codes. Claiming a prize is free. Identity is checked in person "
        "at the claim office, not on the phone.\n"
        "- Say amounts and dates only as the tools give them.\n"
        "- If they want a person, call transfer_to_human. When they are done, say goodbye and "
        "call end_call.\n"
        f"Amounts are in {lot.market.currency}. {_language_rule(lot.market)} {_STYLE}"
    )


class PrizeAgent(PolicyAgent):
    def __init__(self, state: PrizeState, **kwargs: Any) -> None:
        super().__init__(state, instructions=instructions(state), **kwargs)  # type: ignore[arg-type]

    def _screen(self, sentence: str) -> str | None:
        verdict = check_prize_sentence(sentence, self.state.policy)
        if verdict.ok:
            return sentence
        self.state.log.event(
            "policy", rule=verdict.rule, raw=sentence, spoken=verdict.replacement or "",
            agent=type(self).__name__,
        )
        self.state.policy_notes.append(
            f"Your sentence was blocked by policy rule '{verdict.rule}' and not spoken. Do not "
            "repeat it. Take amounts and dates only from tools."
        )
        return verdict.replacement

    async def on_enter(self) -> None:
        s = self.state
        s.log.event("stage", stage="prize_line", market=s.market.code)
        # The AI and recording notices must be heard in full.
        self.session.say(prize_line("greeting", s.lottery), allow_interruptions=False)

    @function_tool()
    async def check_ticket(self, context: RunContext, ticket_code: str) -> Any:
        """Look up a ticket by the 8-digit code printed under its barcode, and read the result
        to the caller.

        Args:
            ticket_code: The code as the caller said it, digits only, e.g. 20124471.
        """
        s = self.state
        chk = check_ticket(s.lottery, ticket_code, s.today())
        s.log.event("tool", name="check_ticket", args={"ticket_code": ticket_code},
                    result=chk.status, matches=chk.matches, gross=chk.gross, tax=chk.tax)
        if chk.status == "not_found":
            s.not_found += 1
            return (
                f"No ticket has the code {chk.code or ticket_code}. Ask the caller to read the "
                "8-digit code under the barcode again, one digit at a time."
            )
        s.checks.append(chk)
        s.policy.allowed_amounts |= {chk.gross, chk.tax, chk.net}
        lines = result_lines(s.lottery, chk)
        for text in lines:
            context.session.say(text, allow_interruptions=False)
        return ToolResult(
            f"Result read to the caller: {chk.status}"
            + (f", prize {fmt_money(chk.gross, s.market)}, claim at the {chk.where}" if chk.status == "win" else "")
            + ". Wait for the caller's answer.",
            reply_required=False,
        )

    @function_tool()
    async def book_claim_appointment(
        self, context: RunContext, full_name: str, date: str, time: str
    ) -> Any:
        """Book a visit to the claim office for a winning ticket that must be claimed there.

        Args:
            full_name: The caller's full name, for the booking.
            date: The visit date, YYYY-MM-DD, from the calendar.
            time: One of the offered times, HH:MM.
        """
        s, lot = self.state, self.state.lottery
        win = s.office_win
        args = {"full_name": full_name, "date": date, "time": time}
        if win is None:
            s.log.event("tool", name="book_claim_appointment", args=args, result="no_office_win")
            return "No checked ticket needs an office visit, so nothing can be booked."
        problem = booking_problem(lot, win, date, time, s.today())
        if problem:
            s.log.event("tool", name="book_claim_appointment", args=args, result="refused", reason=problem)
            return f"Not booked: {problem} Offer another day or time."
        day = datetime.strptime(date, "%Y-%m-%d").date()
        code = booking_code(s.call_id, date, time)
        s.appointment = {"name": full_name, "date": date, "time": time, "code": code.replace(" ", "")}
        s.disposition = "appointment_booked"
        s.log.event("tool", name="book_claim_appointment", args=args, result="booked")
        lang = scripts.lang_of(s.market)
        context.session.say(
            prize_line("booked", lot, office=lot.office, date=say_date(day, lang, weekday=True),
                       time=say_time(time, lang), name=full_name.strip(), code=code),
            allow_interruptions=False,
        )
        return ToolResult("Booking read to the caller. Wait for their answer.", reply_required=False)

    @function_tool()
    async def transfer_to_human(self, context: RunContext, summary: str) -> Any:
        """Pass the call to a human team member.

        Args:
            summary: Two sentences for the team member: what the caller wants and what was done.
        """
        s = self.state
        s.disposition = "transfer"
        s.log.event("tool", name="transfer_to_human", args={"summary": summary})
        self._say_then_hang_up(context, prize_line("transfer", s.lottery))
        return ToolResult("Transfer started; closing line spoken.", reply_required=False)

    @function_tool()
    async def end_call(
        self,
        context: RunContext,
        outcome: Literal["appointment_booked", "checked_only", "no_ticket", "other"],
    ) -> Any:
        """End the call once the caller is done. Say your goodbye in the same reply, before
        calling this.

        Args:
            outcome: How the call ended.
        """
        s = self.state
        s.disposition = s.disposition or outcome
        s.log.event("tool", name="end_call", args={"outcome": outcome})
        context.speech_handle.add_done_callback(lambda _: context.session.shutdown())
        if s.reply_spoke:
            s.goodbye_done = True
            return ToolResult("The call is ending.", reply_required=False)
        s.ending = True
        return "Say one short goodbye sentence."


def booking_problem(lot: Lottery, win: TicketCheck, day_s: str, time_s: str, today: date) -> str | None:
    try:
        day = datetime.strptime(day_s.strip(), "%Y-%m-%d").date()
    except ValueError:
        return "the date must be YYYY-MM-DD."
    last = min(win.deadline or day, today + timedelta(days=lot.booking_window_days))
    if time_s.strip() not in lot.slots:
        return f"the time must be one of {', '.join(lot.slots)}."
    if day.weekday() >= 5:
        return "the claim office is open Monday to Friday only."
    if day <= today:
        return "the visit must be from tomorrow on."
    if day > last:
        return f"the latest possible day is {last.isoformat()}."
    return None


def booking_code(call_id: str, day: str, time: str) -> str:
    """Four digits, spoken one by one."""
    n = int(hashlib.sha1(f"{call_id}|{day}|{time}".encode()).hexdigest(), 16) % 10_000
    return " ".join(f"{n:04d}")


def attach_prize_logging(session: AgentSession, state: PrizeState) -> None:
    @session.on("conversation_item_added")
    def _on_item(ev: Any) -> None:
        item = ev.item
        if not isinstance(item, ChatMessage) or item.role not in ("user", "assistant"):
            return
        state.log.event("turn", role=item.role, text=item.text_content or "",
                        interrupted=item.interrupted, metrics=dict(item.metrics or {}))

    @session.on("close")
    def _on_close(ev: Any) -> None:
        state.log.event(
            "summary",
            scenario="prize_line",
            market=state.market.code,
            disposition=state.disposition or "hung_up",
            tickets=[{"status": c.status, "matches": c.matches, "gross": c.gross} for c in state.checks],
            appointment=state.appointment,
            policy_hits=len(state.log.of_kind("policy")),
            latency=state.log.latency_summary(),
        )
