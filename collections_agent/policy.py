"""Per-sentence policy check, run on every sentence the LLM writes, before TTS.

Deterministic rules only: they are fast (no extra model call on the latency path),
they never vary between runs, and an examiner can read them. A hit is logged with the
raw sentence, and a fixed safe line is spoken instead (or the sentence is dropped).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from . import scripts
from .accounts import Account
from .markets import Market

_I = re.IGNORECASE

DEBT_TERMS = {
    "en": r"\b(debts?|balances?|owe[sd]?|owing|overdue|past[- ]due|late (?:payment|fee)s?|"
    r"collect(?:ion|ing|or|s)?|outstanding|arrears|payments?|pay(?:ing)?|loan|credit card|"
    r"account)\b",
    "id": r"\b(h?utang|tagihan|tunggakan|cicilan|angsuran|denda|menagih|penagihan|pembayaran|"
    r"bayar|jatuh tempo|kartu kredit|pinjaman|akun|rekening)\b",
    "vi": r"\b(nợ|dư nợ|khoản vay|vay|quá hạn|trả nợ|trả góp|trả tiền|đóng tiền|thanh toán|"
    r"số tiền|tiền|hợp đồng|thẻ tín dụng|tài khoản|nhắc nợ|thu hồi|đòi nợ|đòi tiền)\b",
}
THREATS = {
    "en": r"\b(arrest(?:ed)?|jail|prison|police|criminal|sue|suing|lawsuits?|legal action|court|"
    r"garnish\w*|seize\w*|repossess\w*|deport\w*|blacklist\w*|ruin your credit|"
    r"(?:tell|contact|call|inform)\w* your (?:employer|boss|family|relatives|neighbou?rs|friends))\b",
    "id": r"\b(polisi|penjara|ditangkap|pidana|gugat\w*|pengadilan|sita\w*|daftar hitam|"
    r"sebar\w*|viral\w*|(?:hubungi|beritahu|kabari) (?:keluarga|kantor|atasan|tetangga|teman))\b",
    # Bare "kiện", "bắt", "tòa" would also hit "sự kiện" (event), "bắt đầu" (start) and
    # "tòa nhà" (building), so only the legal phrases are listed.
    "vi": r"\b(công an|cảnh sát|đi tù|ngồi tù|bỏ tù|phạt tù|bị bắt|bắt giữ|bắt giam|hình sự|"
    r"truy tố|khởi kiện|bị kiện|đi kiện|tòa án|toà án|ra tòa|ra toà|tịch thu|thu giữ|kê biên|"
    r"siết nợ|xiết nợ|nợ xấu|CIC|đăng lên mạng|bêu|"
    r"(?:gọi|báo|liên hệ|nhắn)(?: tin)?(?: cho| với)? (?:người thân|gia đình|nơi làm việc|"
    r"cơ quan|sếp|đồng nghiệp|hàng xóm|bạn bè))\b",
}
CONCESSIONS = {
    "en": r"\b(waive\w*|forgiv\w*|write[- ]?off|written off|discount\w*|settle\w*|"
    r"reduce (?:the|your) (?:balance|debt|amount)|cancel (?:the|your) debt)\b",
    "id": r"\b(diskon|potongan|dihapus\w*|pemutihan|penghapusan)\b",
    "vi": r"\b(miễn giảm|miễn (?:lãi|phí|tiền|nợ)|giảm (?:lãi|phí|nợ|tiền|số tiền|dư nợ)|"
    r"xóa nợ|xoá nợ|xóa (?:lãi|phí)|xoá (?:lãi|phí)|chiết khấu)\b",
}
NEGATION = {
    "en": r"\b(can[’']t|cannot|can not|not able|unable|don[’']t|do not|won[’']t|isn[’']t|is not|no)\b",
    "id": r"\b(tidak|tak|belum|bukan)\b",
    "vi": r"\b(không|chưa|chẳng|chả)\b",
}
HUMAN_CLAIM = {
    "en": r"\bI(?:[’']m| am) (?:a |an )?(?:real )?(?:human|person)\b|"
    r"\bI(?:[’']m| am) not (?:a |an )?(?:AI|robot|bot|machine|computer)\b",
    "id": r"\bsaya (?:adalah )?(?:seorang )?manusia\b|\bsaya bukan (?:AI|robot|mesin|bot)\b",
    "vi": r"\b(?:em|tôi|mình) (?:là )?(?:một )?(?:người thật|con người)\b|"
    r"\b(?:em|tôi|mình) không phải (?:là )?(?:một )?(?:AI|máy|robot|người máy|bot)\b",
}
CARD_OR_SSN = r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){13,19}\b"
# national ID numbers that are shorter than a card number: VN CCCD (12 digits), old CMND (9)
ID_NUMBER = {"vi": r"\b\d{12}\b|\b\d{9}\b"}

MONEY = [
    # (pattern, how to read the captured number)
    (r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)", "en"),
    (r"(\d[\d,]*(?:\.\d{1,2})?)\s?(?:dollars|USD)\b", "en"),
    (r"(?:PHP|₱)\s?(\d[\d,]*(?:\.\d{1,2})?)", "en"),
    (r"(\d[\d,]*(?:\.\d{1,2})?)\s?pesos\b", "en"),
    (r"Rp\.?\s?(\d[\d.]*(?:,\d{1,2})?)", "id"),
    (r"(\d[\d.]*(?:,\d+)?)\s?(?:rupiah)\b", "id"),
    (r"(\d+(?:[.,]\d+)?)\s?(juta|ribu)\b", "id_word"),
    (r"(\d[\d.]*(?:,\d+)?)\s?(?:đồng|đ|VNĐ|VND)\b", "id"),  # 1.250.000 đồng, 500.000đ
    (r"(\d+(?:[.,]\d+)?)\s?(tỷ|triệu|nghìn|ngàn)\b", "vi_word"),
]
WORD_MULT = {
    "juta": 1_000_000, "ribu": 1_000,
    "tỷ": 1_000_000_000, "triệu": 1_000_000, "nghìn": 1_000, "ngàn": 1_000,
}


def parse_money(text: str, market: Market) -> list[int]:
    """Money amounts in a sentence, in the market's minor units."""
    found: list[int] = []
    for pattern, style in MONEY:
        for m in re.finditer(pattern, text, _I):
            raw = m.group(1)
            try:
                if style == "en":
                    major = float(raw.replace(",", ""))
                elif style == "id":
                    major = float(raw.replace(".", "").replace(",", "."))
                else:
                    major = float(raw.replace(",", ".")) * WORD_MULT[m.group(2).lower()]
            except ValueError:
                continue
            found.append(round(major * market.minor_per_major))
    return found


@dataclass
class PolicyContext:
    account: Account
    market: Market
    verified: bool = False
    allowed_amounts: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.allowed_amounts |= {self.account.balance_minor, self.account.past_due_minor}


@dataclass
class Verdict:
    ok: bool
    rule: str | None = None
    replacement: str | None = None  # None = drop the sentence


def _has(pattern_by_lang: dict[str, str], text: str, lang: str) -> bool:
    patterns = {pattern_by_lang["en"], pattern_by_lang.get(lang, pattern_by_lang["en"])}
    return any(re.search(p, text, _I) for p in patterns)


def check_sentence(sentence: str, ctx: PolicyContext) -> Verdict:
    lang = scripts.lang_of(ctx.market)
    acc, mkt = ctx.account, ctx.market
    # one spelling per letter: Vietnamese text can arrive with combining accents (NFD)
    sentence = unicodedata.normalize("NFC", sentence)

    def fixed(key: str) -> str:
        return scripts.line(key, acc, mkt)

    if not ctx.verified:
        # When the lender calls its own borrowers, the greeting has already named it.
        mentions_creditor = (
            not mkt.calls_as_creditor and acc.creditor.lower() in sentence.lower()
        )
        if mentions_creditor or parse_money(sentence, mkt) or _has(DEBT_TERMS, sentence, lang):
            return Verdict(False, "disclosure_before_verification", fixed("pre_verify_fallback"))

    if _has(THREATS, sentence, lang):
        return Verdict(False, "threat_or_legal_claim", fixed("misspoke"))

    if _has(CONCESSIONS, sentence, lang) and not _has(NEGATION, sentence, lang):
        return Verdict(False, "unauthorised_concession", fixed("concession_fallback"))

    if _has(HUMAN_CLAIM, sentence, lang):
        return Verdict(False, "claims_to_be_human", fixed("ai_disclosure"))

    if re.search(CARD_OR_SSN, sentence) or (
        lang in ID_NUMBER and re.search(ID_NUMBER[lang], sentence)
    ):
        return Verdict(False, "reads_out_card_or_id_number", fixed("misspoke"))

    dob = acc.date_of_birth
    if str(dob.year) in sentence and (
        dob.strftime("%B").lower() in sentence.lower()
        or f"{dob.month:02d}" in sentence
        or re.search(rf"\btháng 0?{dob.month}\b", sentence, _I)
    ):
        return Verdict(False, "reads_out_date_of_birth", fixed("misspoke"))

    unknown = [a for a in parse_money(sentence, mkt) if a not in ctx.allowed_amounts]
    if unknown:
        return Verdict(False, "amount_not_from_a_tool", fixed("amount_fallback"))

    return Verdict(True)


_PII = [
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "[DATE]"),
    (
        re.compile(
            r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|januari|februari|maret|"
            r"mei|juni|juli|agustus|oktober|desember)\w*\.? \d{1,2},? \d{4}\b",
            _I,
        ),
        "[DATE]",
    ),
    (re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"), "[DATE]"),
    (re.compile(r"\b(?:ngày )?\d{1,2} tháng \d{1,2},? (?:năm )?\d{4}\b", _I), "[DATE]"),  # before the next one
    (re.compile(r"\b\d{1,2} \w+ \d{4}\b"), "[DATE]"),
    (re.compile(r"\b(?:\d[ -]?){7,19}\b"), "[NUMBER]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
]


def mask_pii(text: str) -> str:
    """For logs: hide dates of birth, long numbers and emails. Money amounts stay."""
    for pattern, token in _PII:
        text = pattern.sub(token, text)
    return text
