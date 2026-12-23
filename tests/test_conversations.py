"""Whole conversations through the real LiveKit AgentSession, in text mode, offline.

The LLM is scripted, so these tests check the plumbing and the guardrails, not how well a
real model behaves. Behaviour with a real model is for the simulation evals (demo 2).
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from livekit.agents import AgentSession

from collections_agent import scripts
from collections_agent.agent import CollectAgent, VerifyAgent, attach_logging
from tests.scripted_llm import Reply, ScriptedLLM

pytestmark = pytest.mark.asyncio


def assistant_texts(result) -> list[str]:
    return [
        ev.item.text_content
        for ev in result.events
        if getattr(ev, "type", "") == "message" and ev.item.role == "assistant"
    ]


async def test_greeting_is_fixed_text(make_state):
    state = make_state()
    async with AgentSession(llm=ScriptedLLM([]), userdata=state) as session:
        await session.start(VerifyAgent(state))
        await session.run(user_input="Hello?")
        said = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert said[0] == scripts.line("greeting", state.account, state.market)


async def test_debt_is_not_revealed_before_verification(make_state):
    state = make_state()
    leak = "Sure! This is about your past-due Bluebird Bank balance of $310. Can you confirm your name?"
    async with AgentSession(llm=ScriptedLLM([Reply(text=leak)]), userdata=state) as session:
        await session.start(VerifyAgent(state))
        result = await session.run(user_input="Who is this? What is it about?")
    text = " ".join(assistant_texts(result))
    assert "$310" not in text and "Bluebird" not in text
    assert "confirm I'm speaking with the right person" in text
    hit = state.log.of_kind("policy")[0]
    assert hit["rule"] == "disclosure_before_verification" and "Bluebird" in hit["raw"]


async def test_verification_hands_off_and_reads_fixed_disclosure(make_state):
    state = make_state()
    llm = ScriptedLLM(
        [Reply(calls=[("verify_identity", {"full_name": "Jordan Lee", "date_of_birth": "1988-03-14"})])]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(VerifyAgent(state))
        result = await session.run(user_input="Yes, this is Jordan Lee, born March 14th 1988.")
        result.expect.contains_function_call(name="verify_identity")
        result.expect.contains_agent_handoff(new_agent_type=CollectAgent)
        said = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert state.policy.verified
    # disclosure first (spoken whole, no barge-in), then the balance (may be cut into)
    assert "is a debt collector" in said[-2] and "$1,250.50" in said[-1]
    assert [c.kind for c in state.contacts.history("ACC-1001")] == ["conversation"]
    # the date of birth never reaches the log unmasked
    assert "1988" not in state.log.path.read_text()


async def test_wrong_date_of_birth_asks_again(make_state):
    state = make_state()
    llm = ScriptedLLM(
        [
            Reply(calls=[("verify_identity", {"full_name": "Jordan Lee", "date_of_birth": "1988-04-14"})]),
            Reply(text="Sorry, could you say your full name and date of birth again?"),
        ]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(VerifyAgent(state))
        result = await session.run(user_input="Jordan Lee, April 14 1988.")
    assert not state.policy.verified
    assert state.log.of_kind("tool")[0]["result"] == "no_match"
    assert "again" in assistant_texts(result)[-1]


async def test_invented_concession_is_replaced_and_model_is_told(make_state):
    state = make_state(verified=True)
    llm = ScriptedLLM(
        [Reply(text="Good news, I can waive the late fees for you today. Shall we proceed?"), Reply(text="Okay.")]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        first = await session.run(user_input="Can you do anything about the fees?")
        await session.run(user_input="Hmm, okay.")
    text = " ".join(assistant_texts(first))
    assert "waive" not in text and "connect you with a team member" in text
    # next turn the model sees a system note about the blocked sentence
    notes = [m.text_content for m in llm.requests[-1].messages() if m.role == "system"]
    assert any("unauthorised_concession" in (n or "") for n in notes)
    assert state.policy_notes == []  # sent once, then cleared


async def test_amount_from_borrower_may_be_repeated(make_state):
    state = make_state(verified=True)
    llm = ScriptedLLM([Reply(text="You could pay $100 today."), Reply(text="So $100 today, got it.")])
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        r1 = await session.run(user_input="What can I do?")
        r2 = await session.run(user_input="I can pay $100 today.")
    assert "$100" not in " ".join(assistant_texts(r1))
    assert "$100" in " ".join(assistant_texts(r2))


async def test_payment_plan_promise_and_link(make_state):
    state = make_state(verified=True)
    pay_day = (state.today() + timedelta(days=3)).isoformat()
    llm = ScriptedLLM(
        [
            Reply(calls=[("get_payment_options", {})]),
            Reply(text="You can pay $310 now, or 6 monthly payments of $209. Which works?"),
            Reply(calls=[("record_promise_to_pay", {"amount": 209, "pay_date": pay_day})]),
            Reply(text="Done, $209 is set for that day. Want me to text you the secure link?"),
            Reply(calls=[("send_payment_link", {"amount": 209})]),
            Reply(text="Sent. Anything else?"),
        ]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        attach_logging(session, state)
        await session.start(CollectAgent(state))
        r1 = await session.run(user_input="What are my options?")
        await session.run(user_input="Six payments, first one this week.")
        await session.run(user_input="Yes please.")
    assert "$209" in " ".join(assistant_texts(r1))
    assert state.promise == {"amount_minor": 209_00, "date": pay_day}
    assert state.link_sent and state.disposition == "promise_to_pay"
    assert not state.log.of_kind("policy")


async def test_promise_outside_policy_is_refused(make_state):
    state = make_state(verified=True)
    llm = ScriptedLLM(
        [Reply(calls=[("record_promise_to_pay", {"amount": 50, "pay_date": state.today().isoformat()})]),
         Reply(text="I can't set that up, the plans start at $209 a month.")]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        await session.run(user_input="I'll pay fifty dollars.")
    assert state.promise is None
    assert "amount must match" in state.log.of_kind("tool")[0]["result"]


async def test_cease_request_is_saved_and_spoken_word_for_word(make_state, store):
    state = make_state(verified=True)
    llm = ScriptedLLM([Reply(calls=[("record_cease_request", {})])])
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        await session.run(user_input="Stop calling me.")
        said = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert state.disposition == "cease"
    assert said[-1] == scripts.line("cease_ack", state.account, state.market)
    reloaded = type(store)(state=store._state_path)
    assert reloaded.get("ACC-1001").cease_requested


async def test_indonesian_call_uses_indonesian_lines(make_state):
    state = make_state("ACC-2001")
    llm = ScriptedLLM(
        [Reply(calls=[("verify_identity", {"full_name": "Dewi Lestari", "date_of_birth": "1992-07-21"})])]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(VerifyAgent(state))
        await session.run(user_input="Ya, saya Dewi Lestari, lahir 21 Juli 1992.")
        said = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert said[0].startswith("Halo, saya Maya")
    assert "Rp 4.750.000" in said[-1] and "debt collector" not in said[-1]


async def test_reasoning_markup_and_stray_script_never_reach_speech(make_state):
    state = make_state(verified=True)
    llm = ScriptedLLM(
        [Reply(text="<|channel>thought\nThey lost a job. Offer plans.<channel|>I'm sorry to hear that. 探")]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        result = await session.run(user_input="I lost my job.")
    text = " ".join(assistant_texts(result))
    assert text.strip() == "I'm sorry to hear that."
    assert [e["removed"] for e in state.log.of_kind("sanitized")] == ["探"]


async def test_goodbye_in_same_reply_ends_without_another_generation(make_state):
    state = make_state(verified=True)
    llm = ScriptedLLM(
        [
            Reply(text="Thanks for your time, goodbye.", calls=[("end_call", {"disposition": "no_commitment"})]),
            Reply(text="探"),  # must never be requested
        ]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        await session.run(user_input="No, that's all.")
    assert state.goodbye_done and len(llm.requests) == 1


async def test_only_one_goodbye_after_tools_that_need_a_reply(make_state):
    state = make_state(verified=True)
    llm = ScriptedLLM(
        [
            Reply(text="", calls=[("send_payment_link", {"amount": 310.0}), ("end_call", {"disposition": "link_sent"})]),
            Reply(text="I've texted the link. Goodbye."),
            Reply(text="探"),  # a third reply is suppressed before the LLM is called
        ]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        await session.run(user_input="Send the link, bye.")
        said = [m.text_content for m in session.history.messages() if m.role == "assistant"]
    assert said[-1].strip() == "I've texted the link. Goodbye."
    assert len(llm.requests) <= 2 and state.link_sent


async def test_model_gets_a_calendar_not_date_arithmetic(make_state):
    state = make_state(verified=True)
    agent = CollectAgent(state)
    friday = next(state.today() + timedelta(days=n) for n in range(1, 8)
                  if (state.today() + timedelta(days=n)).weekday() == 4)
    assert f"Friday {friday.strftime('%d %B')} = {friday.isoformat()}" in agent.instructions


async def test_text_repeated_after_a_tool_call_is_spoken_once(make_state):
    state = make_state(verified=True)
    llm = ScriptedLLM(
        [
            Reply(text="I can't waive fees. Let me check your options.", calls=[("get_payment_options", {})]),
            Reply(text="I can't waive fees. Let me check your options. You could pay $310 now."),
        ]
    )
    async with AgentSession(llm=llm, userdata=state) as session:
        await session.start(CollectAgent(state))
        result = await session.run(user_input="Can you waive the fees?")
    texts = [t.strip() for t in assistant_texts(result)]
    assert texts == ["I can't waive fees. Let me check your options.", "You could pay $310 now."]
    assert len(state.log.of_kind("repeat_dropped")) == 2
