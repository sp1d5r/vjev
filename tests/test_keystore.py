"""Keys and credits survive a restart and never depend on a store that forgets."""

import json

from vjev.keystore import DurableDict


def test_a_balance_survives_a_new_container(tmp_path):
    path = tmp_path / "keys.json"
    commits = []
    first = DurableDict(path, commit=lambda: commits.append(1))
    first["k:abc"] = {"user_id": "u1"}
    first["c:abc"] = 4_454_400
    assert len(commits) == 2

    second = DurableDict(path)
    assert second.get("k:abc") == {"user_id": "u1"}
    assert second.get("c:abc") == 4_454_400


def test_pop_writes_and_a_missing_pop_does_not(tmp_path):
    path = tmp_path / "keys.json"
    commits = []
    d = DurableDict(path, commit=lambda: commits.append(1))
    d["u:x"] = {"hash": "h"}
    assert d.pop("u:nobody") is None
    assert len(commits) == 1
    assert d.pop("u:x") == {"hash": "h"}
    assert json.loads(path.read_text()) == {}


def test_moving_old_entries_never_overwrites_newer_ones(tmp_path):
    d = DurableDict(tmp_path / "keys.json")
    d["c:abc"] = 10
    added = d.setdefault_many([("c:abc", 999), ("k:new", {"user_id": "u"})])
    assert added == 1
    assert d.get("c:abc") == 10
    assert "k:new" in d
