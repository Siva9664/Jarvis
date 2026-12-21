"""The event log of the memory: any order of exchange gives every device the same memory, and nothing private leaves."""

import itertools
import json
import random
import sqlite3
import time

import pytest

from intelligence.memory import HybridMemoryStore
from intelligence.memory.events import PAGE_EVENTS

SHARE = "trusted_devices"


def store(tmp, name):
    return HybridMemoryStore(tmp / f"{name}.db", device_id=name)


def send(a, b):
    more = True
    while more:
        events, more = a.missing_events(b.have())
        b.apply_events(json.loads(json.dumps(events)), a.device_id)


def sync(a, b):
    send(a, b)
    send(b, a)


def view(s):
    return ({r.id: r.content for r in s.list()},
            {c["memory_id"]: sorted(v["content"] for v in c["versions"]) for c in s.conflicts()})


def test_local_only_never_leaves_the_device(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    private = a.add("secret diary entry", kind="episodic")
    a.correct(private, "secret diary entry, second version")
    shared = a.add("The router is in the hall", share_scope=SHARE, provenance={
        "source": "user", "conflicts": [{"memory_id": private, "content": "secret diary entry"}]})
    assert a.get(private).share_scope == "local_only"  # the default
    events, _ = a.missing_events({})
    assert [e["memory_id"] for e in events] == [shared]
    assert "diary" not in json.dumps(events) and private not in json.dumps(events)
    a.delete(private)
    sync(a, b)
    assert list(view(b)[0]) == [shared]


def test_an_event_from_outside_cannot_change_a_local_memory(tmp_path):
    a = store(tmp_path, "a")
    mine = a.add("My diary is in the blue box")
    forged = {"log": "b/1", "seq": 1, "hlc": "9000000000000-000000-b", "memory_id": mine, "prev": [], "device": "b"}
    a.apply_events([{**forged, "op": "set", "data": {"content": "It is gone", "kind": "semantic"}},
                    {**forged, "seq": 2, "op": "forget", "data": None}], "b")
    assert a.get(mine).content == "My diary is in the blue box"


def test_a_conflict_is_kept_until_the_owner_decides(tmp_path):
    a, b, c = (store(tmp_path, n) for n in "abc")
    room = a.add("The meeting room is 101", share_scope=SHARE)
    sync(a, b)
    a.correct(room, "The meeting room is 202")
    b.correct(room, "The meeting room is 303")
    sync(a, b)
    sync(b, c)
    assert view(a) == view(b) == view(c)
    assert view(c)[1] == {room: ["The meeting room is 202", "The meeting room is 303"]}
    assert [v["shown"] for v in c.conflicts()[0]["versions"]].count(True) == 1
    c.resolve(room, "The meeting room is 202")
    for x, y in ((c, b), (b, a)):
        sync(x, y)
    assert view(a) == view(b) == view(c) == ({room: "The meeting room is 202"}, {})


def test_the_same_edit_or_one_after_the_other_is_no_conflict(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    room = a.add("The meeting room is 101", share_scope=SHARE)
    sync(a, b)
    a.correct(room, "The meeting room is 202")
    b.correct(room, "The meeting room is 202")
    sync(a, b)
    assert a.conflicts() == b.conflicts() == []
    b.correct(room, "The meeting room is 303")
    sync(a, b)
    assert view(a) == view(b) == ({room: "The meeting room is 303"}, {})


def test_a_wrong_clock_does_not_undo_a_later_edit(tmp_path, monkeypatch):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 10 * 365 * 86400)
    room = a.add("The meeting room is 101", share_scope=SHARE)
    monkeypatch.setattr(time, "time", real)
    sync(a, b)
    b.correct(room, "The meeting room is 202")  # b's clock is years behind a's
    sync(a, b)
    assert view(a) == view(b) == ({room: "The meeting room is 202"}, {})
    later = b.add("Something new", share_scope=SHARE)
    hlc = next(e["hlc"] for e in b.missing_events({})[0] if e["memory_id"] == later)
    assert int(hlc[:13]) < (real() + 86400) * 1000  # a's clock was not adopted


def test_the_same_key_learned_on_two_devices_is_one_memory(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    a.add("My exam is on Monday", key="exam.date", share_scope=SHARE)
    b.add("My exam is on Friday", key="exam.date", share_scope=SHARE)
    sync(a, b)
    assert view(a) == view(b) and len(a.list()) == 1 and len(a.conflicts()) == 1


def test_forgetting_wins_over_an_edit_made_meanwhile_and_erases_the_text(tmp_path):
    a, b, c = (store(tmp_path, n) for n in "abc")
    key = a.add("The spare key is under the mat", share_scope=SHARE)
    sync(a, b)
    sync(b, c)
    a.delete(key)
    b.correct(key, "The spare key is under the flowerpot")
    c.correct(key, "The spare key is with the neighbour")
    for x, y in ((b, c), (c, a), (a, b), (b, c)):
        sync(x, y)
    for s, name in ((a, "a"), (b, "b"), (c, "c")):
        assert view(s) == ({}, {}) and s.history(key) == [] and s.search("spare key") == []
        with sqlite3.connect(tmp_path / f"{name}.db") as db:
            kept = str([list(db.execute(f"SELECT * FROM {t}")) for t in (
                "memories", "memories_fts", "memory_history", "memory_events")])
        assert "spare key" not in kept


def test_a_named_fact_can_be_told_again_after_it_was_forgotten(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    first = a.add("My exam is on Monday", key="exam.date", share_scope=SHARE)
    sync(a, b)
    a.delete(first)
    again = a.add("My exam is on Friday", key="exam.date", share_scope=SHARE)
    sync(a, b)
    assert view(a) == view(b) == ({again: "My exam is on Friday"}, {})


def test_no_longer_sharing_keeps_it_here_and_removes_it_there(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    mem = a.add("The car is at the garage")
    mem = a.set_share_scope(mem, SHARE)
    a.correct(mem, "The car is at home")
    sync(a, b)
    assert view(b)[0] == {mem: "The car is at home"}
    kept = a.set_share_scope(mem, "local_only")
    sync(a, b)
    assert view(b)[0] == {} and view(a)[0] == {kept: "The car is at home"}
    assert [h["old_content"] for h in a.history(kept)] == ["The car is at the garage"]


@pytest.mark.parametrize("seed", range(6))
def test_any_order_of_changes_and_exchanges_gives_the_same_memory(tmp_path, seed):
    rnd = random.Random(seed)
    stores = [store(tmp_path, n) for n in "abc"]
    for step in range(40):
        s = rnd.choice(stores)
        known = [r.id for r in s.list()]
        what = rnd.random()
        if what < 0.2 or not known:
            s.add(f"fact {step}", key=rnd.choice([None, "k1", "k2"]), share_scope=SHARE)
        elif what < 0.5:
            s.correct(rnd.choice(known), f"edit {step}")
        elif what < 0.6:
            s.delete(rnd.choice(known))
        else:
            other = rnd.choice([x for x in stores if x is not s])
            events, _ = s.missing_events(other.have())
            rnd.shuffle(events)
            other.apply_events(events[:rnd.randint(0, len(events))], s.device_id)  # the connection can break off
    for _ in range(2):
        for x, y in itertools.combinations(stores, 2):
            sync(x, y)
    assert view(stores[0]) == view(stores[1]) == view(stores[2])
    assert all(x.missing_events(y.have()) == ([], False) for x, y in itertools.permutations(stores, 2))


def test_more_than_one_page(tmp_path):
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    for i in range(PAGE_EVENTS + 20):
        a.add(f"shared fact number {i}", share_scope=SHARE)
    events, more = a.missing_events(b.have())
    assert len(events) == PAGE_EVENTS and more
    send(a, b)
    assert view(a) == view(b)


@pytest.mark.parametrize("change", [
    {"seq": "1"}, {"seq": True}, {"seq": -1}, {"hlc": "now"}, {"op": "run"}, {"prev": "x"}, {"prev": [1]},
    {"memory_id": None}, {"log": "x" * 500}, {"data": {"content": 5}}, {"data": "text"}, {"data": {"content": " "}}])
def test_malformed_events_are_ignored(tmp_path, change):
    a = store(tmp_path, "a")
    good = {"log": "b/1", "seq": 1, "hlc": "1700000000000-000000-b", "op": "set", "memory_id": "m", "prev": [],
            "device": "b", "data": {"content": "hello", "kind": "semantic"}}
    assert a.apply_events([{**good, **change}, None, "x"], "b")["invalid"] == 3
    assert a.list() == [] and a.apply_events([good], "b")["new"] == 1


def test_nobody_else_can_add_to_this_devices_log(tmp_path):
    a = store(tmp_path, "a")
    forged = {"log": a.events.log, "seq": 1, "hlc": "1700000000000-000000-a", "op": "set", "memory_id": "m",
              "prev": [], "device": "a", "data": {"content": "hello", "kind": "semantic"}}
    assert a.apply_events([forged], "b")["new"] == 0
    a.add("first", share_scope=SHARE)


def test_a_database_from_before_the_log_keeps_its_memories(tmp_path):
    from intelligence.memory import store as module

    old = module._SCHEMA.replace("share_scope TEXT NOT NULL DEFAULT 'local_only'",
                                 "sync_scope TEXT NOT NULL DEFAULT 'private'")
    with sqlite3.connect(tmp_path / "a.db") as db:
        db.executescript(old)
        for mem_id, text, scope, gone in (("m1", "shared one", "shared", None), ("m2", "private one", "private", None),
                                          ("m3", "", "shared", 5.0)):
            db.execute("INSERT INTO memories (id, kind, content, norm, source, sync_scope, created_at, updated_at, "
                       "deleted_at) VALUES (?, 'semantic', ?, ?, 'user', ?, 1, 1, ?)", (mem_id, text, text, scope, gone))
    db.close()
    a, b = store(tmp_path, "a"), store(tmp_path, "b")
    assert {r.id: r.share_scope for r in a.list()} == {"m1": SHARE, "m2": "local_only"}
    assert len(a.missing_events({})[0]) == 2
    assert len(store(tmp_path, "a").missing_events({})[0]) == 2  # only once
    sync(a, b)
    assert view(b)[0] == {"m1": "shared one"}
