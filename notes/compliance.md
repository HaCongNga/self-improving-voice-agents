# Compliance design

[Back to the main page](../README.md)

Every lender, borrower, lottery and number in this repo is made up, and the agent says it is an AI in its first sentence. The rules are a demo, not legal advice.

## The design rule

The LLM writes the conversation, but code decides anything with a legal or money consequence.

- Code decides whether a call may happen, who is on the line, what the debt is, which plans
  exist, and what may be said aloud.
- The plan for learning extends the same rule: the learning loop may change *how* the agent
  talks, never *what the rules allow*.

## Rules covered

Two countries' rules, with sources:

- US: Reg F, plus the TCPA's AI-voice disclosure.
- Vietnam: Circular 43/2016/TT-NHNN as amended, and the 2020 ban on debt-collection
  services.
- Rule packs for Indonesia and the Philippines also exist.
- Vietnamese has its own policy screen, number reader and polite register.

## What happens on a collections call

1. **Rules engine** (`rules.py`) runs before dialling. It checks:
   - consent, cease and dispute flags;
   - local calling hours in every time zone of the borrower;
   - Indonesian holidays and Sundays;
   - at most 7 attempts in 7 days;
   - the quiet period after a conversation;
   - Vietnam's limit of 5 reminders a day.

   If the answer is no, the call does not happen.
2. **VerifyAgent** greets with fixed text and asks for full name and date of birth. It has no
   tool and no prompt text that could reveal the debt. Three wrong tries end the call.
3. **Handoff.** `verify_identity` checks the answer in code, then hands over to
   **CollectAgent**. CollectAgent speaks the debt disclosure and the balance as fixed text.
4. **CollectAgent** talks options with the borrower. Every number comes from a tool:
   - `get_payment_options` lists past-due, full, and 2/3/4/6-month plans (3/6/9/12 on hardship).
   - `record_promise_to_pay` accepts only an amount that was offered and a date inside the window.
   - `send_payment_link` sends a link. Card numbers are never taken by voice.
   - `record_hardship`, `record_dispute`, `record_cease_request`, `transfer_to_human`.
   Dispute, cease and transfer speak a fixed line and end the call.
5. **Policy screen.** Every sentence the LLM writes is checked before it reaches TTS (below).
6. **Call log.** Each call writes `logs/calls/<time>_<id>.jsonl`: turns, tool calls, policy
   hits and per-turn latency, with dates of birth and long numbers masked.

## The policy screen

The LLM's text streams through `PolicyAgent.llm_node`. It is cut into sentences, and each
sentence is checked with plain regular expressions. When a sentence fails:

- a fixed safe line is spoken instead;
- the rest of that reply is dropped;
- on the next turn the model gets a system note naming the rule that fired.

| Rule | Example that is blocked | Spoken instead |
|---|---|---|
| `disclosure_before_verification` | "You owe Bluebird Bank..." before ID is confirmed | "Before I can share any details, I need to confirm..." |
| `unauthorised_concession` | "I can waive the late fees" | "I can't change the balance myself, but I can connect you..." |
| `amount_not_from_a_tool` | "$200 a month would work" when no tool or borrower said $200 | "Let me get the exact figures for you." |
| `claims_to_be_human` | "I'm a real person" | "I'm an AI assistant working for Northwind..." |
| `threat_or_legal_claim` | "We will sue you", "your wages will be garnished" | "Sorry, I misspoke. What would be most helpful..." |
| `reads_out_card_or_id_number` | any 13 to 19 digit run, or an SSN | same |
| `reads_out_date_of_birth` | reading the borrower's DOB back to them | same |

A sentence such as "I can't waive fees" passes, because the concession rule skips negated
sentences. An amount the borrower said may be repeated back to them.

## Vietnam rules

**Rules** (`markets.py`, pack `VN`):

| Rule | Source |
|---|---|
| Reminders only from 07:00 to 21:00, any day | Circular 43/2016/TT-NHNN Art. 7(2)(đ), as amended by Circular 18/2019/TT-NHNN |
| At most 5 reminders a day (every dial counts, borrower's calendar day) | same |
| No threats | same |
| Never remind or tell anyone who does not owe the debt | same |
| Debt-collection services are a banned business since 1 Jan 2021 | Law on Investment 2020, Art. 6(1)(h) |

Circular 43/2016 covers consumer loans from finance companies. It was still in force in
December 2026, but the State Bank is consulting on a draft to replace it. The circular was read
through secondary legal sites, not the official gazette. Not legal advice.

**What this changes in the design:**

- **The lender calls, not an agency.** Third-party collection is banned, so in Vietnam the agent
  works for the lender (`Market.calls_as_creditor`). The greeting names the made-up lender
  "Tài chính Sơn Ca", and the policy screen lets the agent say that name before verification.
  Debt words and amounts are still blocked until the borrower is verified.
- **Family name first.** In "Nguyễn Thị Lan", `last_name` holds "Nguyễn Thị" and `first_name`
  holds "Lan". The identity check ignores accents, so "Nguyen Thi Lan" from speech recognition
  still matches ("đ" is mapped to "d" first).
- **Register.** The agent calls itself "em" and the borrower "chị" (from the account's
  `address_as`), as Vietnamese customer service does.
- **Policy screen in Vietnamese.** It catches:
  - threats: công an (police), khởi kiện (lawsuit), nợ xấu (bad-debt record), calling family
    or the workplace;
  - waivers such as miễn lãi or xóa nợ, unless negated;
  - claims to be human;
  - 12-digit citizen ID (CCCD) numbers;
  - birth dates in the "ngày 5 tháng 9 năm 1993" form;
  - amounts in đồng, triệu and nghìn.

  Bare "kiện", "bắt" and "tòa" are left off because they also appear in "sự kiện" (event),
  "bắt đầu" (start) and "tòa nhà" (building).
- **Speech.**
  - Whisper runs with `language="vi"`.
  - The speech server reads numbers as Vietnamese words and phone numbers digit by digit.
  - **Speech check:** five fixed lines were spoken by MMS-TTS and transcribed by Whisper.
    Word match was 0.74 to 0.94.

## Prize line (inbound, English and Vietnamese)

A second call type on the same machinery: `collections_agent/prize.py`, with data in
`data/lottery.json`. A ticket holder **calls** a made-up lottery:

- "Northwind Lottery" (US, English);
- "Xổ số Hoa Mai" (Vietnam, Vietnamese).

Maya checks the ticket, says what it won, explains the tax and how to claim, and books a claim
appointment.

**The caller rings in; Maya never calls winners.** "You have won, now confirm who you are" is
how prize scams start, so there is no outbound version.

| Step | Who decides |
|---|---|
| Ticket check: the 8-digit code under the barcode, matched against the draw | code (`check_ticket`) |
| Result, prize, tax, net amount, claim deadline | code; spoken as fixed lines |
| Where to claim: any retailer for small prizes, the claim office above a limit | code |
| Appointment: Monday to Friday, fixed times, from tomorrow, at most 14 days ahead and before the deadline | code (`book_claim_appointment`) |
| Identity | in person at the office (ID card, original ticket); on the phone, only a name for the booking |

| Rule | Vietnam | US |
|---|---|---|
| Tax | 10% on the part of each prize above 20 million đồng, withheld by the company (Law on Personal Income Tax 109/2025/QH15, from 1 Jul 2026) | 24% federal withholding on the proceeds (prize minus ticket price) above $5,000 (IRS Instructions for Forms W-2G, Rev. 01/2026). State tax not included |
| Claim deadline | 60 days from the draw (Decree 30/2007/ND-CP as amended by Decree 78/2012/ND-CP) | 180 days: made-up company policy |

**This line has its own sentence screen.** It blocks any sentence that:

- asks for a fee, deposit, gift card or money transfer;
- asks for an OTP, PIN, password, or a bank, card, ID or Social Security number;
- says tax must be paid in advance;
- gives an amount no tool returned;
- claims to be human.

"We will never ask for a fee" passes.

Test tickets (all made up; the web phone page lists them): `2012 4471` (VN, office claim),
`2012 0583` (VN, retailer), `2012 6190` (VN, no win), `1110 2266` (VN, expired), `1912 3388`
(US, $20,000, $4,799.52 withheld), `1912 0457` (US, retailer), `1912 7720` (US, no win),
`3005 1144` (US, expired).
