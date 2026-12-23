from __future__ import annotations

from pathlib import Path

import pytest

from collections_agent.accounts import DATA, AccountStore, ContactLog
from collections_agent.agent import new_call_state
from collections_agent.calllog import CallLog


@pytest.fixture
def store(tmp_path: Path) -> AccountStore:
    return AccountStore(seed=DATA / "accounts.json", state=tmp_path / "state.json")


@pytest.fixture
def make_state(tmp_path: Path, store: AccountStore):
    def _make(account_id: str = "ACC-1001", verified: bool = False):
        state = new_call_state(
            account_id,
            store=store,
            contacts=ContactLog(tmp_path / "contacts.jsonl"),
            log=CallLog("test", folder=tmp_path / "calls"),
        )
        state.policy.verified = verified
        return state

    return _make
