"""Connects the planner to this device: its node, the paired devices, the model and the memory.

Only the owner of this device can start it, through the control API. Nothing a peer sends gets here.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import OrderedDict
from datetime import datetime, tzinfo
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from intelligence.memory.scrub import scrub_secrets
from mesh import MeshError
from mesh.node import PeerUnavailable
from mesh.selection import LOW_BATTERY, Offer
from planning.history import Past, describe, period
from planning.intents import CLASSIFY_LIMITS, CLASSIFY_PROMPT, IntentRouter, choose, in_tamil, read_label
from planning.journal import AGAIN, RESUME_SECONDS, STOP, PlanStore, Recorded
from planning.models import ModelOption, choose_model
from planning.runner import PlanRunner, Run, Unreachable
from security.scopes import Scope
from shared.protocols import TaskStep

if TYPE_CHECKING:
    from agent.jarvis_agent.node import JarvisNode

logger = logging.getLogger("jarvis.assistant")
KEEP_RUNS = 50
LINK = "project_link"  # source of the memories that say where a project is
HISTORY = "task_history"  # source of the memories that hold finished tasks
ANSWER_SECONDS = 600  # an answer to "which project?" counts for this long
PROBE_SECONDS = 5
SETTLE_SECONDS = 10
_AGAIN = re.compile(rf"^\s*(?:{AGAIN}|yes|yeah|yep|ok|okay|again|aa?maa?|thirumba(?: run)? pannu|ஆமா|ஆமாம்)\s*[.!]*\s*$", re.I)
_STOP = re.compile(rf"^\s*(?:{STOP}|no|nope|stop|don'?t|vend[ae]m|illa|வேண்டாம்|இல்லை)\s*[.!]*\s*$", re.I)


_FILLER = set("the and for are was were what which when where who how that this with from about have has had you your "
              "our out did does tell told remember know knew said mine".split())


def again_or_stop(text: str) -> Optional[bool]:
    """Only a message that is nothing else than an answer counts."""
    return True if _AGAIN.match(text) else False if _STOP.match(text) else None


def _stems(text: str) -> set:
    return {w[:5] for w in re.findall(r"[^\W_]{2,}", text.lower()) if w not in _FILLER and (len(w) > 2 or not w.isascii())}


class Assistant:
    def __init__(self, node: "JarvisNode"):
        self.node = node
        self.device_id = node.identity.device_id
        self.runs: "OrderedDict[str, Run]" = OrderedDict()
        self._tasks: Dict[str, asyncio.Task] = {}
        self._worlds: Dict[str, Recorded] = {}  # of the plans that are running
        self.store = PlanStore(node.data_dir / "plans.db")
        for run, _ in self.store.runs(finished=True):
            self.runs[run.id] = run

    # --- requests from the owner ------------------------------------------------------------------
    def start(self, text: str) -> Run:
        waiting = self._decided(text)
        if waiting is not None:
            return waiting
        run = self._answered(text) or Run(text)
        self.store.save(run)
        return self._begin(run)

    def _begin(self, run: Run) -> Run:
        self.runs[run.id] = run
        self.runs.move_to_end(run.id)
        while len(self.runs) > KEEP_RUNS:
            oldest = next((i for i in self.runs if i not in self._tasks), None)
            if oldest is None:
                break
            del self.runs[oldest]
        world = self._worlds[run.id] = Recorded(self, self.store, run)
        task = asyncio.get_running_loop().create_task(self._carry_out(run, world))
        self._tasks[run.id] = task
        task.add_done_callback(lambda t: (self._tasks.pop(run.id, None), self._worlds.pop(run.id, None),
                                          t.cancelled() or t.exception()))
        return run

    async def _carry_out(self, run: Run, world: Recorded) -> None:
        try:
            await PlanRunner(world, IntentRouter(world.classify), world.changed).handle(run.text, run)
        finally:
            if not world.closing:
                self.store.finish(run)
                await asyncio.shield(asyncio.to_thread(self.keep_history, run))

    def resume(self) -> List[Run]:
        """Continue the plans that were running when this device stopped. Called once, at the start."""
        continued = []
        for old, seen in self.store.runs(finished=False):
            problem = "the emergency stop is active" if self.node.mesh.estop_state.get("active") else \
                "that was more than a day ago" if time.time() - seen > RESUME_SECONDS else None
            if problem:
                done = ", ".join(s["name"] for s in old.steps if s["status"] == "done") or "nothing"
                old.state, old.finished_at, old.choices, old.asked_at = "failed", time.time(), [], None
                old.reply = f"This was interrupted, and I did not continue because {problem}. Finished before: {done}."
                self.log("plan_result", old.id, {"state": "failed", "reason": problem})
                self.store.finish(old)
                self.runs[old.id] = old
                continue
            self.log("plan_resumed", old.id, {"finished_steps": [s["name"] for s in old.steps]})
            continued.append(self._begin(Run(old.text, id=old.id, chosen=old.chosen, steps=old.steps,
                                             resumed=old.resumed + 1, started_at=old.started_at)))
        return continued

    def decide_repeat(self, run_id: str, again: bool) -> bool:
        """The owner decided whether a step that may already have run should run again."""
        world = self._worlds.get(run_id)
        return world is not None and world.answer(again)

    def _decided(self, text: str) -> Optional[Run]:
        """The plan this message answers, when exactly one waits for "run it again" or "stop here"."""
        asked = [r for r in self.runs.values() if r.asked_at and time.time() - r.asked_at < ANSWER_SECONDS]
        decision = again_or_stop(text)
        if len(asked) != 1 or decision is None or not self.decide_repeat(asked[0].id, decision):
            return None
        return asked[0]

    def _answered(self, text: str) -> Optional[Run]:
        """The earlier request again, when this only says which project was meant ("the AI club one")."""
        last = next(reversed(self.runs.values()), None)
        if last is None or last.state != "needs_input" or not last.choices \
                or time.time() - (last.finished_at or 0) > ANSWER_SECONDS or IntentRouter.is_action(text):
            return None
        chosen = choose(text, last.choices)
        return Run(last.text, chosen=chosen) if chosen else None

    async def wait(self, run_id: str, seconds: float) -> None:
        task = self._tasks.get(run_id)
        if task is not None:
            await asyncio.wait([task], timeout=seconds)

    def cancel(self, run_id: str) -> bool:
        task = self._tasks.get(run_id)
        return bool(task and task.cancel())

    async def stop(self) -> None:
        """This device stops. Running plans are left as they are and continue at the next start."""
        for world in self._worlds.values():
            world.closing = True
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # --- devices ----------------------------------------------------------------------------------
    def reachable(self, device_id: str) -> bool:
        return device_id == self.device_id or self.node.mesh.is_connected(device_id)

    def name_of(self, device_id: str) -> str:
        peer = self.node.trust.get(device_id)
        return self.node.name if device_id == self.device_id else peer.identity.name if peer else device_id

    async def step_state(self, device_id: str, task_id: str) -> Dict[str, Any]:
        try:
            return await self.node.mesh.task_state(device_id, task_id)
        except (PeerUnavailable, asyncio.TimeoutError) as exc:
            raise Unreachable(str(exc) or "no answer in time") from exc

    async def offers(self, settle: bool = False) -> List[Offer]:
        """This device and every paired one, with live data from those that answer. `settle`: this device has just
        started, so wait a little for the others to connect."""
        node, mesh = self.node, self.node.mesh
        peers = node.trust.list()
        until = time.monotonic() + SETTLE_SECONDS
        while settle and time.monotonic() < until and any(p.address and not mesh.is_connected(p.device_id) for p in peers):
            await asyncio.sleep(0.1)
        own_caps, own_live, probes = await asyncio.gather(
            asyncio.to_thread(node.capabilities), asyncio.to_thread(node.live_status),
            asyncio.gather(*(self._probe(p.device_id) for p in peers)))
        own_live["estop"] = bool(mesh.estop_state.get("active"))
        found = [Offer(self.device_id, own_caps, own_live, 0.0, name=node.name)]
        for peer, live in zip(peers, probes, strict=True):
            known = mesh.remote_capabilities.get(peer.device_id) or await asyncio.to_thread(
                node.remembered_capabilities, peer.device_id)
            found.append(Offer(peer.device_id, known, live.live if live else {}, live.latency_s if live else 0.0,
                               name=peer.identity.name, online=live is not None))
        return found

    async def _probe(self, device_id: str) -> Optional[Offer]:
        if not self.node.mesh.is_connected(device_id):
            return None
        return await self.node.mesh.probe(device_id, PROBE_SECONDS)

    async def execute(self, device_id: str, tool: str, arguments: Dict[str, Any], *, project: Optional[str],
                      task_type: str, origin: str, task_id: str) -> Dict[str, Any]:
        mesh = self.node.mesh
        if device_id == self.device_id:
            done = await mesh.run_local(tool, arguments, project=project, origin=origin, task_id=task_id)
        else:
            try:
                done = await mesh.delegate(device_id, tool, arguments, project=project, task_type=task_type,
                                           origin=origin, task_id=task_id)
            except (MeshError, asyncio.TimeoutError) as exc:
                raise Unreachable(str(exc) or "no answer in time") from exc
        self.app_started(device_id, done)
        return done

    def app_started(self, device_id: str, done: Dict[str, Any]) -> None:
        if (done.get("result") or {}).get("running") and done.get("task_id"):
            self.node.mesh.apps[done["task_id"]] = device_id  # so that it can be stopped

    async def submit(self, device_id: str, steps: List[Tuple[str, Dict[str, Any]]], *, project: Optional[str],
                     task_type: str, task_id: Optional[str] = None) -> Dict[str, Any]:
        known = next((e for e in self.node.mesh.queue.entries(500) if e["task_id"] == task_id), None)
        if known:  # handed over just before this device stopped
            return {"task_id": task_id, "device": device_id, "queued": known["state"] == "waiting",
                    "message": f"The task for {self.name_of(device_id)} was handed over before I was interrupted."}
        return await self.node.mesh.submit(device_id, [TaskStep(tool=t, arguments=a) for t, a in steps],
                                           project=project, task_type=task_type, task_id=task_id)

    # --- models -----------------------------------------------------------------------------------
    def _own_options(self, live: Dict[str, Any], caps: Dict[str, Any]) -> List[ModelOption]:
        return [self._option(self.device_id, model, stats, live, caps, local=True, owner_device=True,
                             device_name=self.node.name)
                for model, stats in self.node.runtime.usable_models().items()]

    @staticmethod
    def _option(device_id: str, model: str, stats: Dict[str, Any], live: Dict[str, Any], caps: Dict[str, Any],
                **fields: Any) -> ModelOption:
        def number(value: Any) -> Optional[float]:
            return float(value) if isinstance(value, (int, float)) and value >= 0 else None

        backend, _, name = model.partition(":")
        battery = number(live.get("battery_percent"))
        in_memory = live.get("loaded_models")  # {backend: [model, ...]}
        in_memory = in_memory.get(backend) if isinstance(in_memory, dict) else None
        return ModelOption(device_id, model, free_ram_mb=int(number(live.get("ram_available_mb")) or 0),
                           gpu_mb=int(number((caps.get("gpu") or {}).get("memory_mb")) or 0),
                           ram_mb=int(number(stats.get("ram_mb")) or 0) or None,
                           gpu_free_mb=None if live.get("vram_free_mb") is None else int(number(live["vram_free_mb"]) or 0),
                           tasks=[t for t in stats["tasks"] if isinstance(t, str)] if isinstance(stats.get("tasks"), list) else None,
                           size_b=number(stats.get("params_b")), active=stats.get("active") is True,
                           low_battery=battery is not None and battery < LOW_BATTERY and live.get("on_ac_power") is False,
                           tokens_per_second=number(stats.get("tokens_per_second")),
                           idle_seconds=number(stats.get("idle_seconds")),
                           loaded=name in in_memory if isinstance(in_memory, list) else None, **fields)

    async def model_options(self, offers: List[Offer]) -> List[ModelOption]:
        options: List[ModelOption] = []
        for offer in offers:
            if offer.device_id == self.device_id:
                options += await asyncio.to_thread(self._own_options, offer.live, offer.capabilities)
            elif offer.online and not offer.live.get("estop"):
                peer = self.node.trust.get(offer.device_id)
                stats = offer.capabilities.get("model_stats") or {}
                options += [self._option(offer.device_id, model, stats.get(model) or {}, offer.live,
                                         offer.capabilities, latency_s=offer.latency_s, device_name=offer.name,
                                         owner_device=peer is not None and peer.has_scope(Scope.APPROVE))
                            for model in offer.capabilities.get("available_models") or []]
        return options

    def classify(self, text: str) -> Optional[str]:
        """Ask the quickest model on this device for a label. Runs in a worker thread."""
        choice = choose_model("classify_tamil" if in_tamil(text) else "classify", self._own_options(self.node.live_status(), self.node.capabilities()))
        if choice.option is None:
            return None
        answer = self.node.runtime.generate([{"role": "system", "content": CLASSIFY_PROMPT},
                                             {"role": "user", "content": text}], choice.option.model,
                                            **CLASSIFY_LIMITS)
        return read_label(answer)

    async def generate(self, option: ModelOption, messages: List[Dict[str, str]], think: Optional[bool] = None,
                       **limits: int) -> str:
        if option.local:
            return await asyncio.to_thread(self.node.runtime.generate, messages, option.model, think, **limits)
        return await self.node.mesh.generate(option.device_id, messages, option.model, think=think, **limits)

    async def converse(self, option: ModelOption, text: str) -> str:
        if not option.local:
            return await self.node.mesh.ask(option.device_id, text)
        result = await asyncio.to_thread(self.node.runtime.engine(model=option.model).respond, "control", text)
        if not result.ok:
            raise RuntimeError(result.error or "no model answered")
        return result.content

    # --- memory -----------------------------------------------------------------------------------
    async def remember(self, text: str, unless_known: bool = False) -> str:
        if unless_known:
            known = await asyncio.to_thread(self.node.runtime.memory.list, limit=20)
            if text.strip() in [r.content for r in known]:
                return text.strip()
        return (await asyncio.to_thread(self.node.runtime.learning.learn, text)).content

    async def recall(self, query: str) -> List[str]:
        """Memories that share a meaningful word with the question. The search itself always returns its nearest
        entries, however far they are, and "I remember..." must not be said about those."""
        hits = await asyncio.to_thread(self.node.runtime.memory.search, query, 10)
        wanted = _stems(query)
        return [h.content for h in hits if wanted & _stems(h.content)][:5]

    # --- where projects are, as told by the owner -------------------------------------------------------
    async def links(self) -> Dict[str, Dict[str, str]]:
        """{project: {part of it, or "": device id}}"""
        found: Dict[str, Dict[str, str]] = {}
        for r in await asyncio.to_thread(self.node.runtime.memory.list, "project", 1000):
            link = r.provenance.get("link")
            if r.source == LINK and isinstance(link, dict):
                found.setdefault(link["project"], {})[link["service"]] = link["device_id"]
        return found

    async def link(self, project: str, device_id: str, service: str) -> None:
        def save() -> None:
            memory, key = self.node.runtime.memory, f"project_link.{project}.{service}"
            part = f"The {service} of {project}" if service else f"Project {project}"
            old = memory.get_by_key(key)
            if old is not None:
                memory.delete(old.id)
            memory.add(f"{part} is on {self.name_of(device_id)}.", kind="project", source=LINK, key=key,
                       provenance={"link": {"project": project, "device_id": device_id, "service": service}})
        await asyncio.to_thread(save)

    # --- task history (only when the owner switched it on) ---------------------------------------------
    def zone(self) -> Optional[tzinfo]:
        """The owner's timezone; without one, that of this device."""
        name = self.node.settings["timezone"]
        return ZoneInfo(name) if name else datetime.now().astimezone().tzinfo

    def keep_history(self, run: Run) -> None:
        if not self.node.settings["task_history"]:
            return
        for number, part in enumerate(run.parts):
            if not part.get("project") or not part.get("device_id") or part["status"] not in ("done", "failed"):
                continue
            task = {"run_id": run.id, "project": part["project"], "device_id": part["device_id"],
                    "device": self.name_of(part["device_id"]), "task_type": part["task_type"], "state": part["status"],
                    "result": scrub_secrets(part["reply"].splitlines()[0])[:200] if part["reply"] else "",
                    "finished_at": run.finished_at or time.time(), "feedback": None}
            try:
                self.node.runtime.memory.add(describe(task, self.zone()) + ".", kind="episodic", source=HISTORY,
                                             mem_id=f"{run.id}-{number}", provenance={"task": task})
            except Exception:  # noqa: BLE001 - the task itself is finished and reported
                logger.exception("Could not add %s to the task history", run.id)

    def history(self, limit: int = 1000) -> List[Dict[str, Any]]:
        """Finished tasks, newest first."""
        found = [dict(r.provenance["task"], id=r.id) for r in self.node.runtime.memory.list("episodic", limit=limit)
                 if r.source == HISTORY and isinstance(r.provenance.get("task"), dict)]
        return sorted(found, key=lambda t: t["finished_at"], reverse=True)

    def feedback(self, run_id: str, good: bool, note: str = "") -> bool:
        """What the owner thought of a finished task. Kept with it in the history."""
        tasks = [t for t in self.history() if t["run_id"] == run_id]
        for task in tasks:
            mem_id = task.pop("id")
            self.node.runtime.memory.annotate(mem_id, task={**task, "feedback": {"good": good, "note": note}})
        return bool(tasks)

    async def past(self, when: Optional[str], now: float) -> Past:
        if not self.node.settings["task_history"]:
            return Past(False)
        zone = self.zone()
        start, end = period(when, datetime.fromtimestamp(now, zone))
        tasks = await asyncio.to_thread(self.history)
        return Past(True, [dict(t, told=describe(t, zone)) for t in tasks
                           if start.timestamp() <= t["finished_at"] < end.timestamp()])

    def log(self, event: str, run_id: str, detail: Dict[str, Any]) -> None:
        logger.info("%s %s: %s", run_id, event, detail)
        self.node.gate.audit.record(event, task_id=run_id, requester="this device", detail=detail)
