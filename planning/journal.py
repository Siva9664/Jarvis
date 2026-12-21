"""Keeps every running plan on disk, so that it continues after a restart or a lost connection.

A plan is a fixed program: the same request and the same answers from outside always lead to the same next step. So
each call to the outside (a tool on a device, a model's text, which devices are there) is written down before it
starts and again with its result. To continue, the plan is run again from the top and finished calls are answered
from these notes, which brings it back to exactly where it was. Nothing finished runs twice.

The one call that was under way is looked up on the device that had it:

    finished there              its stored result is used
    still running or waiting    JARVIS waits for it
    never started               it is started now
    may have run, at least partly, or the device cannot tell
                                the owner is asked before it runs again; steps that only read are simply repeated

An approval is never reused: it was good for one action, and a step that starts again asks again.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from mesh import MeshError
from mesh.selection import Offer
from planning.history import Past
from planning.models import ModelOption
from planning.runner import READ_ONLY, Run, Unreachable
from security.gate import NOT_ANSWERED

KEEP_RUNS = 50
RESUME_SECONDS = 24 * 3600  # a plan interrupted longer ago is not continued
RETURN_SECONDS = 6 * 3600  # how long a plan waits for a device that went away
POLL_SECONDS = 0.5
AGAIN, STOP = "Run it again", "Stop here"
INTERRUPTED = "interrupted"  # how the executor's message about a cut-off task begins

_SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (run_id TEXT PRIMARY KEY, finished INTEGER NOT NULL DEFAULT 0, run TEXT NOT NULL,
    created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS steps (run_id TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
    device_id TEXT, tool TEXT, arguments TEXT, task_id TEXT, state TEXT NOT NULL, result TEXT,
    started_at REAL NOT NULL, finished_at REAL, PRIMARY KEY (run_id, seq));
CREATE TABLE IF NOT EXISTS approvals (approval_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, task_id TEXT NOT NULL,
    tool TEXT, risk TEXT, asked_at REAL NOT NULL, decision TEXT, decided_at REAL);
"""


class CannotResume(RuntimeError):
    """The notes do not fit the plan, for example because JARVIS was updated in between."""


@dataclass
class SavedStep:
    seq: int
    kind: str
    key: str
    device_id: Optional[str]
    tool: Optional[str]
    task_id: Optional[str]
    state: str  # started, done
    result: Any
    started_at: float


class PlanStore:
    def __init__(self, path: Path):
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        os.chmod(path, 0o600)  # plans hold the owner's words, code and command output
        with self._lock:
            self._db.execute("PRAGMA secure_delete = ON")
            self._db.executescript(_SCHEMA)

    def _run(self, sql: str, *args: Any) -> List[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # --- plans ------------------------------------------------------------------------------------
    def save(self, run: Run) -> None:
        now = time.time()
        self._run("INSERT INTO plans VALUES (?,0,?,?,?) ON CONFLICT(run_id) DO UPDATE SET run = excluded.run, "
                  "updated_at = excluded.updated_at", run.id, json.dumps(run.to_dict()), run.started_at, now)

    def finish(self, run: Run) -> None:
        """The plan is over. What it did stays in `run`; code and output it worked with are erased."""
        self.save(run)
        self._run("UPDATE plans SET finished = 1 WHERE run_id = ?", run.id)
        self._run("DELETE FROM steps WHERE run_id = ?", run.id)
        old = f"(SELECT run_id FROM plans WHERE finished = 1 ORDER BY created_at DESC LIMIT -1 OFFSET {KEEP_RUNS})"
        self._run(f"DELETE FROM approvals WHERE run_id IN {old}")
        self._run(f"DELETE FROM plans WHERE run_id IN {old}")

    def runs(self, finished: bool) -> List[Tuple[Run, float]]:
        """(run, when it last changed), oldest first."""
        known = Run.__dataclass_fields__
        return [(Run(**{k: v for k, v in json.loads(r["run"]).items() if k in known}), r["updated_at"])
                for r in self._run("SELECT * FROM plans WHERE finished = ? ORDER BY created_at", int(finished))]

    # --- steps ------------------------------------------------------------------------------------
    def begin(self, run_id: str, seq: int, kind: str, key: str, device_id: Optional[str] = None,
              tool: Optional[str] = None, arguments: Any = None, task_id: Optional[str] = None) -> None:
        self._run("INSERT INTO steps VALUES (?,?,?,?,?,?,?,?,'started',NULL,?,NULL) ON CONFLICT(run_id, seq) DO UPDATE "
                  "SET task_id = excluded.task_id, started_at = excluded.started_at, state = 'started', result = NULL",
                  run_id, seq, kind, key, device_id, tool, json.dumps(arguments), task_id, time.time())

    def done(self, run_id: str, seq: int, result: Any) -> None:
        self._run("UPDATE steps SET state = 'done', result = ?, finished_at = ? WHERE run_id = ? AND seq = ?",
                  json.dumps(result), time.time(), run_id, seq)

    def steps(self, run_id: str) -> List[SavedStep]:
        return [SavedStep(r["seq"], r["kind"], r["key"], r["device_id"], r["tool"], r["task_id"], r["state"],
                          json.loads(r["result"]) if r["result"] else None, r["started_at"])
                for r in self._run("SELECT * FROM steps WHERE run_id = ? ORDER BY seq", run_id)]

    def fix_copies(self, device_id: str) -> List[str]:
        """Workspaces on this device that an unfinished plan still works in."""
        rows = self._run("SELECT result FROM steps JOIN plans USING (run_id) WHERE finished = 0 AND tool = 'start_fix' "
                         "AND state = 'done' AND device_id = ?", device_id)
        found = [(json.loads(r["result"]).get("result") or {}).get("workspace") for r in rows]
        return [w for w in found if w]

    # --- approvals --------------------------------------------------------------------------------
    def asked(self, challenge: Dict[str, Any]) -> None:
        task = str(challenge.get("task_id"))
        self._run("INSERT OR IGNORE INTO approvals SELECT ?, run_id, ?, ?, ?, ?, NULL, NULL FROM plans "
                  "WHERE ? LIKE run_id || '-%'", challenge.get("approval_id"), task, challenge.get("tool_name"),
                  str(challenge.get("risk_level")), time.time(), task)

    def answered(self, approval_id: str, decision: str) -> None:
        self._run("UPDATE approvals SET decision = ?, decided_at = ? WHERE approval_id = ?", decision, time.time(),
                  approval_id)

    def approvals(self, run_id: str) -> List[Dict[str, Any]]:
        return [dict(r) for r in self._run("SELECT * FROM approvals WHERE run_id = ? ORDER BY asked_at", run_id)]

    def close(self) -> None:
        with self._lock:
            self._db.close()


def _key(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class Recorded:
    """The world of one plan (`planning.runner.World`), with every call noted or answered from the notes."""

    def __init__(self, world: Any, store: PlanStore, run: Run):
        self.inner, self.store, self.run = world, store, run
        self.device_id: str = world.device_id
        self.saved = store.steps(run.id)
        self._earlier, run.steps = run.steps, []  # the notes of the plan so far keep their times
        self._at = 0
        self._diverged = False
        self._settled = run.resumed == 0  # after a restart, give the other devices a moment to connect
        self._answer: Optional[asyncio.Future] = None
        self.closing = False  # this device is stopping: leave everything as it is, to continue later

    @property
    def replaying(self) -> bool:
        return not self._diverged and self._at < len(self.saved)

    # --- the runner's notes -------------------------------------------------------------------------
    def changed(self, run: Run) -> None:
        if self.closing:
            return
        last = len(run.steps) - 1
        if self.replaying and 0 <= last < len(self._earlier) and self._earlier[last]["name"] == run.steps[last]["name"]:
            run.steps[last]["at"] = self._earlier[last]["at"]
        if not self.replaying:
            self.store.save(run)

    def log(self, event: str, run_id: str, detail: Dict[str, Any]) -> None:
        if not self.closing and not self.replaying:  # otherwise it is in the audit log already
            self.inner.log(event, run_id, detail)

    # --- notes of calls -----------------------------------------------------------------------------
    def _take(self, kind: str, key: str) -> Tuple[int, Optional[SavedStep]]:
        if self.closing:
            raise asyncio.CancelledError
        self._at += 1
        if self._diverged or self._at > len(self.saved):
            return self._at, None
        saved = self.saved[self._at - 1]
        if (saved.kind, saved.key) != (kind, key):
            self._diverged, self._at = True, self.saved[-1].seq
            raise CannotResume("my notes do not fit this plan any more (was JARVIS updated?)")
        return saved.seq, saved

    async def _noted(self, kind: str, about: Any, call: Callable[[], Awaitable[Any]],
                     device_id: Optional[str] = None) -> Any:
        """A call that changes nothing, so it can be made again if its answer was lost."""
        seq, saved = self._take(kind, _key(about))
        if saved is None or saved.state != "done":
            self.store.begin(self.run.id, seq, kind, _key(about), device_id)
            try:
                value = {"value": await self._while_connected(call, device_id)}
            except Exception as exc:  # noqa: BLE001 - the plan reacts to failures, so they are part of the notes
                if isinstance(exc, ValueError):
                    value = {"refused": str(exc)}
                else:
                    value = {"failed": str(exc)}
            self.store.done(self.run.id, seq, value)
        else:
            value = saved.result
        if "refused" in value:
            raise ValueError(value["refused"])
        if "failed" in value:
            raise RuntimeError(value["failed"])
        return value["value"]

    async def _while_connected(self, call: Callable[[], Awaitable[Any]], device_id: Optional[str]) -> Any:
        """Ask again after the device has come back, instead of waiting for an answer that was lost."""
        if device_id in (None, self.device_id):
            return await call()
        while True:
            asking = asyncio.ensure_future(call())
            try:
                while not asking.done() and self.inner.reachable(device_id):
                    await asyncio.wait([asking], timeout=POLL_SECONDS)
                if asking.done() and (asking.exception() is None or self.inner.reachable(device_id)):
                    return asking.result()
            finally:
                if not asking.done():
                    asking.cancel()
                await asyncio.gather(asking, return_exceptions=True)
            await self._device_back(device_id)

    async def offers(self) -> List[Offer]:
        async def ask() -> List[Dict[str, Any]]:
            settle, self._settled = not self._settled, True
            return [asdict(o) for o in await self.inner.offers(settle=settle)]
        return [Offer(**o) for o in await self._noted("offers", None, ask)]

    async def model_options(self, offers: List[Offer]) -> List[ModelOption]:
        async def ask() -> List[Dict[str, Any]]:
            return [asdict(o) for o in await self.inner.model_options(offers)]
        return [ModelOption(**o) for o in await self._noted("models", None, ask)]

    async def generate(self, option: ModelOption, messages: List[Dict[str, str]], think: Optional[bool] = None,
                       **limits: int) -> str:
        return await self._noted("generate", [option.device_id, option.model, messages],
                                 lambda: self.inner.generate(option, messages, think, **limits), option.device_id)

    async def converse(self, option: ModelOption, text: str) -> str:
        return await self._noted("converse", [option.device_id, option.model, text],
                                 lambda: self.inner.converse(option, text), option.device_id)

    async def recall(self, query: str) -> List[str]:
        return await self._noted("recall", query, lambda: self.inner.recall(query))

    async def links(self) -> Dict[str, Dict[str, str]]:
        return await self._noted("links", None, self.inner.links)

    async def link(self, project: str, device_id: str, service: str) -> None:
        await self._noted("link", [project, device_id, service], lambda: self.inner.link(project, device_id, service))

    async def past(self, when: Optional[str], now: float) -> Past:
        async def ask() -> Dict[str, Any]:
            return asdict(await self.inner.past(when, now))
        return Past(**await self._noted("past", [when, now], ask))

    async def remember(self, text: str) -> str:
        cut_off = self.replaying  # it may have been stored without the plan hearing about it
        return await self._noted("remember", text, lambda: self.inner.remember(text, unless_known=cut_off))

    async def submit(self, device_id: str, steps: List[Tuple[str, Dict[str, Any]]], *, project: Optional[str],
                     task_type: str) -> Dict[str, Any]:
        task_id = f"{self.run.id}-queued-{self._at + 1}"  # the queue on this device takes each id once
        return await self._noted("submit", [device_id, steps, project, task_type], lambda: self.inner.submit(
            device_id, steps, project=project, task_type=task_type, task_id=task_id))

    def classify(self, text: str) -> Optional[str]:
        """Called from a worker thread, while the plan waits for it."""
        seq, saved = self._take("classify", _key(text))
        if saved is not None and saved.state == "done":
            return saved.result
        self.store.begin(self.run.id, seq, "classify", _key(text))
        label = self.inner.classify(text)
        self.store.done(self.run.id, seq, label)
        return label

    # --- steps on a device ----------------------------------------------------------------------------
    async def execute(self, device_id: str, tool: str, arguments: Dict[str, Any], *, project: Optional[str],
                      task_type: str, origin: str, task_id: str) -> Dict[str, Any]:
        key = _key([device_id, tool, arguments, project, origin])
        seq, saved = self._take("execute", key)
        if self._diverged:
            task_id = f"{task_id}-new"  # the notes used the plain id for something else

        def call(used_id: str) -> Awaitable[Dict[str, Any]]:
            return self.inner.execute(device_id, tool, arguments, project=project, task_type=task_type, origin=origin,
                                      task_id=used_id)

        async def start(used_id: str) -> Dict[str, Any]:
            self.store.begin(self.run.id, seq, "execute", key, device_id, tool, arguments, used_id)
            return await self._started(call, used_id, device_id, tool, time.time())

        if saved is None:
            done = await start(task_id)
        elif saved.state == "done":
            done = saved.result
            if not (done.get("result") or {}).get("running"):
                return done
            if await self._app_runs(device_id, saved.task_id or task_id):
                self.inner.app_started(device_id, done)
                return done
            if not await self._may_repeat(tool, device_id, "was started before the interruption, but it is not running "
                                          "any more. Shall I start it again?"):
                done = dict(done, success=False, result={}, error="it was started before the interruption and is not "
                            "running any more")
            else:
                done = await start(_next_id(saved.task_id or task_id))
        else:
            done = await self._settle(call, start, saved.task_id or task_id, device_id, tool, saved.started_at)
        # A device that restarted in the middle says so; that also needs a decision.
        while not done.get("success") and str(done.get("error") or "").startswith(INTERRUPTED):
            used = str(done.get("task_id") or task_id)
            if tool not in READ_ONLY and not await self._may_repeat(
                    tool, device_id, "was cut off when that device restarted. It may have run partly. Shall I run it "
                                     "again?"):
                done = _refused(used)
                break
            done = await start(_next_id(used))
        self.store.done(self.run.id, seq, done)
        return done

    async def _started(self, call: Callable[[str], Awaitable[Dict[str, Any]]], task_id: str, device_id: str, tool: str,
                       since: float) -> Dict[str, Any]:
        """Wait for a step. If contact is lost for good, wait for the device and find out what happened."""
        working = asyncio.ensure_future(call(task_id))
        try:
            while not working.done():  # a short break in the connection is bridged by the mesh itself
                await asyncio.wait([working], timeout=POLL_SECONDS)
                away = not working.done() and not self.inner.reachable(device_id)
                self.run.waiting_for = self.inner.name_of(device_id) if away else None
            self.run.waiting_for = None
            return working.result()
        except asyncio.CancelledError:
            if self.closing:  # do not cancel it on the device: the plan continues after the restart
                working.add_done_callback(lambda f: f.cancelled() or f.exception())
                raise
            working.cancel()
            await asyncio.gather(working, return_exceptions=True)
            raise
        except Unreachable:
            if self.inner.reachable(device_id):
                raise  # it is there, but did not finish in time

        async def start(used_id: str) -> Dict[str, Any]:
            return await self._started(call, used_id, device_id, tool, time.time())
        return await self._settle(call, start, task_id, device_id, tool, since)

    async def _settle(self, call: Callable[[str], Awaitable[Dict[str, Any]]],
                      start: Callable[[str], Awaitable[Dict[str, Any]]], task_id: str, device_id: str, tool: str,
                      since: float) -> Dict[str, Any]:
        """A step was under way when this device stopped or lost contact. What became of it?"""
        found = await self._state_of(device_id, task_id)
        state = found.get("state")
        if state == "completed" and found.get("completion"):
            done = found["completion"]
            if not done.get("success") and NOT_ANSWERED in str(done.get("error")):
                return await start(_next_id(task_id))  # nothing ran, because nobody could answer. Ask again
            return done
        if state == "unknown" and (found.get("known_for") or 0) > time.time() - since + 5:
            state = "never"  # the device has kept records since before we asked, so the request never arrived
        if state in ("running", "accepted", "never"):
            return await self._started(call, task_id, device_id, tool, since)  # the device runs an id only once
        if tool not in READ_ONLY and not await self._may_repeat(
                tool, device_id, "was under way when I was interrupted. It may have run, at least partly. Shall I run "
                                 "it again?"):
            return _refused(task_id)
        return await start(_next_id(task_id))

    async def _state_of(self, device_id: str, task_id: str) -> Dict[str, Any]:
        while True:
            await self._device_back(device_id)
            try:
                return await self.inner.step_state(device_id, task_id)
            except Unreachable:
                await asyncio.sleep(POLL_SECONDS)
            except MeshError:  # an older version there does not know the question
                return {"state": "unknown"}

    async def _app_runs(self, device_id: str, task_id: str) -> bool:
        return bool((await self._state_of(device_id, task_id)).get("app_running"))

    async def _device_back(self, device_id: str) -> None:
        if self.inner.reachable(device_id):
            return
        deadline = time.time() + RETURN_SECONDS
        self.run.waiting_for = self.inner.name_of(device_id)
        self.store.save(self.run)
        try:
            while not self.inner.reachable(device_id):
                if time.time() > deadline:
                    raise Unreachable(f"{self.run.waiting_for} did not come back")
                await asyncio.sleep(POLL_SECONDS)
        finally:
            self.run.waiting_for = None

    # --- asking the owner -------------------------------------------------------------------------------
    async def _may_repeat(self, tool: str, device_id: str, why: str) -> bool:
        run, before = self.run, (self.run.state, self.run.reply)
        run.state, run.choices, run.asked_at = "needs_input", [AGAIN, STOP], time.time()
        run.reply = f"“{tool.replace('_', ' ')}” on {self.inner.name_of(device_id)} {why}"
        self._answer = asyncio.get_running_loop().create_future()
        self.store.save(run)
        self.inner.log("plan_question", run.id, {"tool": tool, "device": device_id})
        try:
            again = await self._answer
            self.inner.log("plan_answer", run.id, {"tool": tool, "repeat": again})
            return again
        finally:
            self._answer, run.asked_at, run.choices = None, None, []
            run.state, run.reply = before

    def answer(self, again: bool) -> bool:
        """The owner decided. False if nothing was asked."""
        if self._answer is None or self._answer.done():
            return False
        self._answer.set_result(again)
        return True


def _next_id(task_id: str) -> str:
    """A device runs an id only once, so a repeated step needs a new one."""
    found = re.fullmatch(r"(.*)-again(\d+)", task_id)
    return f"{found.group(1)}-again{int(found.group(2)) + 1}" if found else f"{task_id}-again1"


def _refused(task_id: str) -> Dict[str, Any]:
    return {"task_id": task_id, "success": False, "result": {},
            "error": "it may already have run, at least partly, and you decided not to run it again"}
