"""Synthetic borrower accounts, identity checks and the contact history.

Flags that change during calls (cease, dispute, hardship) are written to a separate
state file, so the seed data in data/accounts.json is never modified.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

FLAGS = ("cease_requested", "dispute_open", "hardship_flag")
FAMILY_NAME_FIRST = {"VN"}


@dataclass
class Account:
    account_id: str
    first_name: str
    last_name: str
    date_of_birth: date
    phone: str
    market: str
    timezones: list[str]
    creditor: str
    product: str
    last4: str
    balance_minor: int
    past_due_minor: int
    days_past_due: int
    consent_to_call: bool
    cease_requested: bool = False
    dispute_open: bool = False
    hardship_flag: bool = False
    # Vietnamese calls address the borrower by kinship term + given name ("chị Lan").
    address_as: str = ""

    @property
    def full_name(self) -> str:
        # Vietnamese names put the family name first: last_name holds family + middle names
        # ("Nguyễn Thị"), first_name the given name ("Lan") that people are called by.
        if self.market in FAMILY_NAME_FIRST:
            return f"{self.last_name} {self.first_name}"
        return f"{self.first_name} {self.last_name}"

    @property
    def masked_phone(self) -> str:
        return "*" * (len(self.phone) - 2) + self.phone[-2:]


def _norm_name(text: str) -> list[str]:
    # "đ" has no ASCII decomposition, so map it first or "Đặng" would lose its D
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return [t for t in re.split(r"[^a-z]+", text.lower()) if t]


def name_matches(account: Account, spoken: str) -> bool:
    """Both first and last name must appear, in any order (\"Lee, Jordan\" counts)."""
    tokens = set(_norm_name(spoken))
    return set(_norm_name(account.first_name)) <= tokens and set(
        _norm_name(account.last_name)
    ) <= tokens


def verify_identity(account: Account, full_name: str, date_of_birth: str) -> bool:
    """Right-party check: full name plus date of birth (ISO YYYY-MM-DD from the LLM)."""
    try:
        dob = date.fromisoformat(date_of_birth.strip())
    except ValueError:
        return False
    return name_matches(account, full_name) and dob == account.date_of_birth


class AccountStore:
    def __init__(self, seed: Path = DATA / "accounts.json", state: Path = DATA / "state.json"):
        self._state_path = state
        raw = json.loads(seed.read_text())["accounts"]
        overlay = json.loads(state.read_text()) if state.exists() else {}
        self._accounts: dict[str, Account] = {}
        for row in raw:
            row = {**row, "date_of_birth": date.fromisoformat(row["date_of_birth"])}
            row.update(overlay.get(row["account_id"], {}))
            self._accounts[row["account_id"]] = Account(**row)

    def get(self, account_id: str) -> Account:
        return self._accounts[account_id]

    def by_phone(self, phone: str) -> Account | None:
        return next((a for a in self._accounts.values() if a.phone == phone), None)

    def all(self) -> list[Account]:
        return list(self._accounts.values())

    def save_flags(self, account: Account) -> None:
        overlay = json.loads(self._state_path.read_text()) if self._state_path.exists() else {}
        overlay[account.account_id] = {k: getattr(account, k) for k in FLAGS}
        self._state_path.write_text(json.dumps(overlay, indent=2))


@dataclass
class Contact:
    account_id: str
    at: datetime  # UTC
    kind: str  # "attempt" (any dial) or "conversation" (talked about the debt with the borrower)

    def to_json(self) -> str:
        row = asdict(self)
        row["at"] = self.at.isoformat()
        return json.dumps(row)


@dataclass
class ContactLog:
    path: Path = DATA / "contacts.jsonl"
    _rows: list[Contact] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self._rows.append(
                        Contact(r["account_id"], datetime.fromisoformat(r["at"]), r["kind"])
                    )

    def history(self, account_id: str) -> list[Contact]:
        return [c for c in self._rows if c.account_id == account_id]

    def add(self, account_id: str, kind: str, at: datetime | None = None) -> Contact:
        c = Contact(account_id, at or datetime.now(timezone.utc), kind)
        self._rows.append(c)
        with self.path.open("a") as f:
            f.write(c.to_json() + "\n")
        return c
