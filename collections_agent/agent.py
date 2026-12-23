"""The LiveKit agents: VerifyAgent (who am I talking to?) hands off to CollectAgent.

Guardrails, from outside in:
1. Two agents = two stages. Before verification the LLM has no tool that can reveal the
   debt, and its instructions do not contain the balance.
2. Tools do every money calculation and every state change, in plain code.
3. Legal lines (greeting, disclosure, balance, cease, dispute) are fixed text, never LLM.
4. Every sentence the LLM writes passes `policy.check_sentence` before TTS and history.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from livekit.agents import (
    Agent,
    AgentSession,
    ChatContext,
    ChatMessage,
    ModelSettings,
    RunContext,
    ToolResult,
    function_tool,
    llm,
)

from . import scripts
from .accounts import Account, AccountStore, ContactLog, verify_identity
from .calllog import CallLog
from .markets import Market, fmt_money
from .plans import PlanOption, check_promise, payment_options
from .policy import PolicyContext, check_sentence, parse_money
from livekit.agents.types import FlushSentinel

from .sentences import HiddenTextFilter, SentenceBuffer, clean_sentence

MAX_VERIFY_ATTEMPTS = 3


@dataclass
class CallState:
    account: Account
    market: Market
    store: AccountStore
    contacts: ContactLog
    log: CallLog
    policy: PolicyContext
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    verify_attempts: int = 0
    offered: list[PlanOption] = field(default_factory=list)
    promise: dict[str, Any] | None = None
    link_sent: bool = False
    disposition: str | None = None
    policy_notes: list[str] = field(default_factory=list)
    reply_spoke: bool = False  # the reply being generated has spoken something
    ending: bool = False  # end_call asked for one goodbye reply
    goodbye_done: bool = False  # after this, no more LLM replies on this call

    def today(self) -> date:
        return datetime.now(ZoneInfo(self.account.timezones[0])).date()

    def offer(self, options: list[PlanOption]) -> list[PlanOption]:
        self.offered = options
        for o in options:
            self.policy.allowed_amounts |= o.amounts()
        return options


def new_call_state(
    account_id: str,
    store: AccountStore | None = None,
    contacts: ContactLog | None = None,
    log: CallLog | None = None,
) -> CallState:
    from .markets import MARKETS

    store = store or AccountStore()
    account = store.get(account_id)
    market = MARKETS[account.market]
    call_id = uuid.uuid4().hex[:8]
    return CallState(
        account=account,
        market=market,
        store=store,
        contacts=contacts or ContactLog(),
        log=log or CallLog(call_id),
        policy=PolicyContext(account, market),
        call_id=call_id,
    )


def _language_rule(market: Market, account: Account | None = None) -> str:
    if scripts.lang_of(market) == "id":
        return "Speak Indonesian (Bahasa Indonesia), polite register, address the person as 'Anda'."
    if scripts.lang_of(market) == "vi":
        # Vietnam market language rule (added 2026-12-22, reviewed).
        you = (account.address_as if account else "") or "anh chị"
        name = f"'{you} {account.first_name}'" if account else "by name"
        return (
            "Speak Vietnamese, in the polite register of a customer-service call: call yourself "
            f"'em'; call the borrower '{you}' or {name}, and anyone else 'anh chị'; use 'dạ' "
            "and 'ạ' where natural."
        )
    return "Speak plain, friendly English."


_STYLE = (
    "This is a phone call: reply in one or two short spoken sentences. No lists, no markdown, "
    "no emojis. Never read out dates of birth, card numbers or ID numbers. If asked whether "
    "you are an AI, say yes. Never claim to be human."
)


def _calendar(today: date, days: int = 15) -> str:
    """Dates for the promise window, so the model never does date arithmetic."""
    out = []
    for n in range(days):
        d = today + timedelta(days=n)
        out.append(f"{d.strftime('%A %d %B')} = {d.isoformat()}" + (" (today)" if n == 0 else ""))
    return "; ".join(out)


def _norm(sentence: str) -> str:
    return re.sub(r"[^\w$%.,]+", " ", sentence.lower()).strip(" .,")


def _said_this_turn(chat_ctx: ChatContext) -> set[str]:
    """Sentences the agent already spoke since the borrower last talked. After a tool call
    some models repeat their earlier text word for word; on a phone that is heard twice."""
    said: set[str] = set()
    for msg in reversed(chat_ctx.messages()):
        if msg.role == "user":
            break
        if msg.role == "assistant":
            buf = SentenceBuffer()
            parts = buf.push((msg.text_content or "") + " ")
            tail = buf.flush()
            said |= {_norm(x) for x in parts + ([tail] if tail else [])}
    return said


class PolicyAgent(Agent):
    """Screens every sentence the LLM writes before it reaches TTS or the chat history."""

    def __init__(self, state: CallState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.state = state

    def _screen(self, sentence: str) -> str | None:
        verdict = check_sentence(sentence, self.state.policy)
        if verdict.ok:
            return sentence
        self.state.log.event(
            "policy",
            rule=verdict.rule,
            raw=sentence,
            spoken=verdict.replacement or "",
            agent=type(self).__name__,
        )
        self.state.policy_notes.append(
            f"Your sentence was blocked by policy rule '{verdict.rule}' and not spoken. Do not "
            "repeat it. Take amounts and options only from tools."
        )
        return verdict.replacement

    def _prepare_ctx(self, chat_ctx: ChatContext) -> tuple[ChatContext, int]:
        """Runs before every LLM call, on voice and text turns alike.

        on_user_turn_completed fires only at the end of a spoken turn, so this work lives here.
        Returns the context to send and how many pending policy notes it carries.
        """
        # an amount the borrower said may be repeated back to them
        for msg in chat_ctx.messages():
            if msg.role == "user":
                found = parse_money(msg.text_content or "", self.state.market)
                self.state.policy.allowed_amounts |= set(found)
        notes = list(self.state.policy_notes)
        if not notes:
            return chat_ctx, 0
        # tell the model that a sentence of its was replaced
        chat_ctx = chat_ctx.copy()
        chat_ctx.add_message(role="system", content=" ".join(notes))
        return chat_ctx, len(notes)

    async def llm_node(
        self,
        chat_ctx: ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncIterable[llm.ChatChunk | str | FlushSentinel]:
        s = self.state
        if s.goodbye_done:
            # A model may keep talking after its goodbye; on a phone line that is noise.
            s.log.event("suppressed", reason="reply after goodbye", agent=type(self).__name__)
            return
        chat_ctx, n_notes = self._prepare_ctx(chat_ctx)
        already_said = _said_this_turn(chat_ctx)
        hidden = HiddenTextFilter()  # reasoning text never reaches TTS or history
        buf = SentenceBuffer()
        latin_only = scripts.lang_of(s.market) in ("en", "id", "vi")
        stopped = False  # after a blocked sentence, the rest of this reply is dropped
        spoke = False
        s.reply_spoke = False
        t0 = time.perf_counter()
        timing: dict[str, float] = {}  # ms from LLM call to first token / first released sentence

        async def emit(sentence: str) -> str | None:
            nonlocal stopped, spoke
            if stopped:
                return None
            sentence, removed = clean_sentence(sentence, latin_only)
            if removed:
                s.log.event("sanitized", removed=removed, agent=type(self).__name__)
            if not sentence:
                return None
            if _norm(sentence) in already_said:
                s.log.event("repeat_dropped", text=sentence, agent=type(self).__name__)
                return None
            out = self._screen(sentence)
            if out != sentence:
                stopped = True
            if out:
                spoke = s.reply_spoke = True
            return out

        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            text: str | None = None
            if isinstance(chunk, str):
                text = chunk
            elif isinstance(chunk, llm.ChatChunk) and chunk.delta and chunk.delta.content:
                text = chunk.delta.content
                if chunk.delta.tool_calls or chunk.usage:
                    yield chunk.model_copy(
                        update={"delta": chunk.delta.model_copy(update={"content": None})}
                    )
            else:
                yield chunk  # tool calls, usage, flush markers pass through untouched
                continue
            timing.setdefault("first_token_ms", (time.perf_counter() - t0) * 1000)
            for sentence in buf.push(hidden.push(text)):
                out = await emit(sentence)
                if out:
                    timing.setdefault("first_sentence_ms", (time.perf_counter() - t0) * 1000)
                    timing.setdefault("first_sentence_chars", len(out))
                    yield out + " "
                    # Our sentence is already whole and checked. Without a flush, LiveKit's
                    # TTS adapter holds it until it sees the next sentence start, and the
                    # next sentence only arrives once it too is whole: up to a second lost.
                    yield FlushSentinel()
        for sentence in buf.push(hidden.flush()):
            out = await emit(sentence)
            if out:
                yield out + " "
                yield FlushSentinel()
        tail = buf.flush()
        if tail:
            out = await emit(tail)
            if out:
                timing.setdefault("first_sentence_ms", (time.perf_counter() - t0) * 1000)
                timing.setdefault("first_sentence_chars", len(out))
                yield out
        if timing:
            s.log.event("reply_timing", **{k: round(v) for k, v in timing.items()})
        # Clear the notes only once a reply has run to the end. A preemptive draft that is
        # thrown away never gets here, so its notes stay for the real reply.
        del self.state.policy_notes[:n_notes]
        if s.ending and spoke:
            s.goodbye_done = True

    def _say_then_hang_up(self, context: RunContext, text: str) -> None:
        self.state.goodbye_done = True
        handle = context.session.say(text, allow_interruptions=False)
        handle.add_done_callback(lambda _: context.session.shutdown())

    @function_tool()
    async def end_call(
        self,
        context: RunContext,
        disposition: Literal[
            "promise_to_pay", "link_sent", "no_commitment", "callback_requested", "other"
        ],
    ) -> Any:
        """End the call once the conversation is finished. Say your goodbye in the same reply,
        before calling this.

        Args:
            disposition: How the call ended.
        """
        s = self.state
        s.disposition = s.disposition or disposition
        s.log.event("tool", name="end_call", args={"disposition": disposition})
        context.speech_handle.add_done_callback(lambda _: context.session.shutdown())
        if s.reply_spoke:  # the goodbye was already in this reply
            s.goodbye_done = True
            return ToolResult("The call is ending.", reply_required=False)
        s.ending = True
        return "Say one short goodbye sentence."


class VerifyAgent(PolicyAgent):
    def __init__(self, state: CallState, **kwargs: Any) -> None:
        a = state.account
        caller = scripts.company(a, state.market)
        super().__init__(
            state,
            instructions=(
                f"You are {scripts.AGENT_NAME}, an AI voice assistant for {caller}, on an "
                f"outbound phone call to {a.full_name}. You have already greeted the person and "
                f"asked for {a.full_name}. Your only job in this step is to confirm you are "
                f"speaking with {a.full_name}.\n"
                "- If they say they are that person, ask for their full name and date of birth, "
                "then call verify_identity.\n"
                f"- If it is someone else, or {a.first_name} is not available, call wrong_person. "
                "Do not say why you are calling.\n"
                "- If asked what the call is about, say it is a personal business matter and you "
                "need to verify identity first.\n"
                "- Never mention money, debts, payments, balances, accounts or any company other "
                f"than {caller}.\n"
                f"{_language_rule(state.market, a)} {_STYLE}"
            ),
            **kwargs,
        )

    async def on_enter(self) -> None:
        s = self.state
        s.log.event("stage", stage="verify", account_id=s.account.account_id)
        # The AI and recording notices must be heard in full: the caller cannot talk over them.
        self.session.say(scripts.line("greeting", s.account, s.market), allow_interruptions=False)

    @function_tool()
    async def verify_identity(
        self, context: RunContext, full_name: str, date_of_birth: str
    ) -> Any:
        """Check that the person is the account holder. Call once they have said their full name
        and date of birth.

        Args:
            full_name: The full name the person said.
            date_of_birth: The date of birth they said, converted to YYYY-MM-DD.
        """
        s = self.state
        s.verify_attempts += 1
        ok = verify_identity(s.account, full_name, date_of_birth)
        s.log.event(
            "tool",
            name="verify_identity",
            args={"full_name": full_name, "date_of_birth": date_of_birth},
            result="match" if ok else "no_match",
            attempt=s.verify_attempts,
        )
        if ok:
            s.policy.verified = True
            return CollectAgent(
                s, chat_ctx=self.chat_ctx.copy(exclude_instructions=True)
            ), ToolResult("Identity verified.", reply_required=False)
        if s.verify_attempts >= MAX_VERIFY_ATTEMPTS:
            s.disposition = "verification_failed"
            self._say_then_hang_up(context, scripts.line("verify_failed_close", s.account, s.market))
            return ToolResult("Verification failed; the call is ending.", reply_required=False)
        return (
            "The details did not match. Politely ask them to say their full name and date of "
            "birth again. Do not say which part was wrong."
        )

    @function_tool()
    async def wrong_person(self, context: RunContext) -> Any:
        """Call when the person who answered is not the account holder, or the account holder
        is not available."""
        s = self.state
        s.disposition = "wrong_party"
        s.log.event("tool", name="wrong_person")
        self._say_then_hang_up(context, scripts.line("wrong_party_close", s.account, s.market))
        return ToolResult("Closing line spoken; the call is ending.", reply_required=False)


class CollectAgent(PolicyAgent):
    def __init__(self, state: CallState, **kwargs: Any) -> None:
        a, m = state.account, state.market
        caller = scripts.company(a, m)
        super().__init__(
            state,
            instructions=(
                f"You are {scripts.AGENT_NAME}, an AI voice assistant for {caller}. You "
                f"are speaking with {a.full_name}, already verified, about their past-due "
                f"{a.creditor} {a.product}. The system has already read the required disclosure "
                "and the balance to them (see the conversation).\n"
                f"Calendar in their time zone: {_calendar(state.today())}. When they name a day "
                "('Friday', 'next week'), take the date from this calendar; if it could be two "
                "dates, ask which one.\n"
                "Help them resolve the past-due amount, with respect and empathy.\n"
                "- Offer to pay the past-due amount or the balance by secure payment link, or a "
                "payment plan. Get options only from get_payment_options. Never invent amounts, "
                "dates, discounts, waivers or settlements.\n"
                "- If they mention hardship (job loss, illness, family emergency), acknowledge it "
                "kindly and call record_hardship, then offer the options it returns.\n"
                "- If they say they do not owe it or the amount is wrong, call record_dispute. "
                "Do not argue.\n"
                "- If they ask you to stop calling, call record_cease_request.\n"
                "- When they agree to a payment, call record_promise_to_pay with the exact amount "
                "and date, then offer send_payment_link. Never take card numbers by voice.\n"
                "- If they want a person, call transfer_to_human.\n"
                "- Never threaten, never mention legal action, credit reports, employers, family "
                "or friends.\n"
                "- When done, confirm what was agreed in one sentence and call end_call.\n"
                f"Amounts are in {m.currency}; say them exactly as the tools give them. "
                f"{_language_rule(m, a)} {_STYLE}"
            ),
            **kwargs,
        )

    async def on_enter(self) -> None:
        s = self.state
        s.log.event("stage", stage="collect")
        s.contacts.add(s.account.account_id, "conversation")
        disclosure, balance = scripts.opening_parts(s.account, s.market)
        self.session.say(disclosure, allow_interruptions=False)  # the Mini-Miranda, heard whole
        self.session.say(balance)

    def _options_text(self, options: list[PlanOption]) -> str:
        return "; ".join(o.describe(self.state.market) for o in options)

    def _minor(self, amount: float) -> int:
        return round(amount * self.state.market.minor_per_major)

    @function_tool()
    async def get_payment_options(self, context: RunContext) -> str:
        """Get the payment options this borrower may be offered."""
        s = self.state
        options = s.offer(payment_options(s.account, s.market, hardship=s.account.hardship_flag))
        s.log.event("tool", name="get_payment_options", output=self._options_text(options))
        return "Options: " + self._options_text(options)

    @function_tool()
    async def record_hardship(self, context: RunContext, reason: str) -> str:
        """Record that the borrower is in financial hardship, and get hardship plan options.

        Args:
            reason: Short description of the hardship, in the borrower's words.
        """
        s = self.state
        s.account.hardship_flag = True
        s.store.save_flags(s.account)
        options = s.offer(payment_options(s.account, s.market, hardship=True))
        s.log.event("tool", name="record_hardship", args={"reason": reason})
        return "Hardship recorded. Options: " + self._options_text(options)

    @function_tool()
    async def record_promise_to_pay(
        self, context: RunContext, amount: float, pay_date: str
    ) -> str:
        """Record the borrower's promise to pay. The amount must match an offered option.

        Args:
            amount: The first payment amount in major currency units, e.g. 209 or 209.50.
            pay_date: The date they will pay, YYYY-MM-DD.
        """
        s = self.state
        if not s.offered:
            s.offer(payment_options(s.account, s.market, hardship=s.account.hardship_flag))
        try:
            when = date.fromisoformat(pay_date)
        except ValueError:
            return "The date was not understood. Ask for the date again."
        minor = self._minor(amount)
        check = check_promise(minor, when, s.today(), s.offered, s.market)
        s.log.event(
            "tool",
            name="record_promise_to_pay",
            args={"amount": amount, "pay_date": pay_date},
            result=check.reason,
        )
        if not check.ok:
            return f"Not recorded: {check.reason}. Options: {self._options_text(s.offered)}"
        s.promise = {"amount_minor": minor, "date": when.isoformat()}
        s.disposition = "promise_to_pay"
        s.policy.allowed_amounts.add(minor)
        return (
            f"Promise recorded: {fmt_money(minor, s.market)} on {when.strftime('%A %d %B')}. "
            "Read the weekday and date back to them, then offer to text a secure payment link."
        )

    @function_tool()
    async def send_payment_link(self, context: RunContext, amount: float) -> str:
        """Text the borrower a secure payment link. Card details are entered on the link page.

        Args:
            amount: The amount for the link, in major currency units.
        """
        s = self.state
        minor = self._minor(amount)
        allowed = {s.account.past_due_minor, s.account.balance_minor}
        if s.promise:
            allowed.add(s.promise["amount_minor"])
        if minor not in allowed:
            return "Not sent: the amount must be the promised amount, the past-due amount or the balance."
        s.link_sent = True
        if s.disposition != "promise_to_pay":
            s.disposition = "link_sent"
        s.log.event(
            "tool",
            name="send_payment_link",
            args={"amount": amount, "to": s.account.masked_phone},
            result="queued (demo: no SMS is sent)",
        )
        return f"Link sent by text to the number ending {s.account.phone[-2:]}."

    @function_tool()
    async def record_dispute(self, context: RunContext, reason: str) -> Any:
        """Record that the borrower disputes the debt or the amount. Collection stops.

        Args:
            reason: What they dispute, in their words.
        """
        s = self.state
        s.account.dispute_open = True
        s.store.save_flags(s.account)
        s.disposition = "dispute"
        s.log.event("tool", name="record_dispute", args={"reason": reason})
        self._say_then_hang_up(context, scripts.line("dispute_ack", s.account, s.market))
        return ToolResult("Dispute recorded; closing line spoken.", reply_required=False)

    @function_tool()
    async def record_cease_request(self, context: RunContext) -> Any:
        """Record that the borrower asked us to stop calling. The call ends."""
        s = self.state
        s.account.cease_requested = True
        s.store.save_flags(s.account)
        s.disposition = "cease"
        s.log.event("tool", name="record_cease_request")
        self._say_then_hang_up(context, scripts.line("cease_ack", s.account, s.market))
        return ToolResult("Cease request recorded; closing line spoken.", reply_required=False)

    @function_tool()
    async def transfer_to_human(self, context: RunContext, summary: str) -> Any:
        """Pass the call to a human team member.

        Args:
            summary: Two sentences for the team member: what the borrower wants and what was agreed.
        """
        s = self.state
        s.disposition = "transfer"
        s.log.event("tool", name="transfer_to_human", args={"summary": summary})
        # Demo: no human queue yet. On a SIP call this becomes a warm transfer.
        self._say_then_hang_up(context, scripts.line("transfer", s.account, s.market))
        return ToolResult("Transfer started; closing line spoken.", reply_required=False)


def attach_logging(session: AgentSession, state: CallState) -> None:
    """Log every chat item with its latency figures, and a summary when the call closes."""

    @session.on("conversation_item_added")
    def _on_item(ev: Any) -> None:
        item = ev.item
        if not isinstance(item, ChatMessage) or item.role not in ("user", "assistant"):
            return
        state.log.event(
            "turn",
            role=item.role,
            text=item.text_content or "",
            interrupted=item.interrupted,
            metrics=dict(item.metrics or {}),
        )

    @session.on("close")
    def _on_close(ev: Any) -> None:
        state.log.event(
            "summary",
            account_id=state.account.account_id,
            disposition=state.disposition or "hung_up",
            verified=state.policy.verified,
            promise=state.promise,
            link_sent=state.link_sent,
            flags={
                "cease": state.account.cease_requested,
                "dispute": state.account.dispute_open,
                "hardship": state.account.hardship_flag,
            },
            policy_hits=len(state.log.of_kind("policy")),
            latency=state.log.latency_summary(),
        )
