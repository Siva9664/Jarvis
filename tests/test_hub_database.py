"""Several hub processes may open the same new data folder at the same moment."""

import multiprocessing
import sqlite3
from contextlib import closing

import pytest

from backend.app.db import database
from backend.app.db.database import MIGRATION_COLUMNS, Database

PROCESSES, ROUNDS = 6, 20


def open_all(folder, barrier, results):
    """One process: open every round's database at the same moment as the other processes."""
    for number in range(ROUNDS):
        barrier.wait(timeout=60)
        try:
            Database(folder / f"hub-{number}.db")
            results.put(None)
        except Exception as exc:  # noqa: BLE001 - reported by the test
            results.put(f"round {number}: {exc!r}")


def layout(path):
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        return (conn.execute("PRAGMA journal_mode").fetchone()[0],
                conn.execute("SELECT type, name, sql FROM sqlite_master ORDER BY type, name").fetchall())


OLD_SCHEMA = ("CREATE TABLE devices (device_id TEXT PRIMARY KEY, status TEXT);"
              "CREATE TABLE approvals (approval_id TEXT PRIMARY KEY, status TEXT);")


@pytest.mark.parametrize("existing", [None, OLD_SCHEMA], ids=["empty_folder", "older_database"])
def test_processes_that_start_together_all_open_the_same_database(tmp_path, existing):
    for number in range(ROUNDS if existing else 0):
        with closing(sqlite3.connect(tmp_path / f"hub-{number}.db")) as conn:
            conn.executescript(existing)
    ctx = multiprocessing.get_context("spawn")
    barrier, results = ctx.Barrier(PROCESSES), ctx.Queue()
    workers = [ctx.Process(target=open_all, args=(tmp_path, barrier, results), daemon=True) for _ in range(PROCESSES)]
    for w in workers:
        w.start()
    try:
        answers = [results.get(timeout=90) for _ in range(PROCESSES * ROUNDS)]
    finally:
        for w in workers:
            w.join(timeout=10)
            if w.is_alive():
                w.kill()
    assert [a for a in answers if a] == []
    alone = tmp_path / "alone.db"
    if existing:
        with closing(sqlite3.connect(alone)) as conn:
            conn.executescript(existing)
    Database(alone)
    expected = layout(alone)
    assert expected[0] == "wal"
    for number in range(ROUNDS):
        assert layout(tmp_path / f"hub-{number}.db") == expected
    with closing(sqlite3.connect(alone)) as conn:
        for table, columns in MIGRATION_COLUMNS.items():
            assert set(columns) <= {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def test_a_setup_that_fails_leaves_nothing_behind(tmp_path, monkeypatch):
    """The schema and the added columns are one transaction."""
    def fail(_conn):
        raise RuntimeError("power cut")

    monkeypatch.setattr(database, "_add_missing_columns", fail)
    with pytest.raises(RuntimeError):
        Database(tmp_path / "hub.db")
    assert layout(tmp_path / "hub.db")[1] == []
    monkeypatch.undo()
    Database(tmp_path / "hub.db")
    assert layout(tmp_path / "hub.db")[1]


def test_a_database_that_stays_locked_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "BUSY_SECONDS", 0.2)
    Database(tmp_path / "hub.db")
    with closing(sqlite3.connect(tmp_path / "hub.db")) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            Database(tmp_path / "hub.db")
