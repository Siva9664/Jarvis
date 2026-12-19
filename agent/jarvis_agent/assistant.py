"""Connects the planner to this device: its node, the paired devices, the model and the memory.

Only the owner of this device can start it, through the control API. Nothing a peer sends gets here.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from mesh import MeshError
from mesh.selection import Offer
from planning.intents import CLASSIFY_PROMPT, IntentRouter, choose
from planning.models import ModelOption, choose_model
from planning.runner import PlanRunner, Run, Unreachable
from security.scopes import Scope
from shared.protocols import TaskStep

if TYPE_CHECKING:
    from agent.jarvis_agent.node import JarvisNode

logger = logging.getLogger("jarvis.assistant")
KEEP_RUNS = 50
ANSWER_SECONDS = 600  # an answer to "which project?" counts for this long
PROBE_SECONDS = 5


_FILLER = set("the and for are was were what which when where who how that this with from about have has had you your "
              "our out did does tell told remember know knew said mine".split())


def _stems(text: str) -> set:
    return {w[:5] for w in re.findall(r"[^\W_]{2,}", text.lower()) if w not in _FILLER and (len(w) > 2 or not w.isascii())}


class Assistant:
    def __init__(self, node: "JarvisNode"):
        self.node = node
        self.device_id = node.identity.device_id
        self.runs: "OrderedDict[str, Run]" = OrderedDict()
        self._tasks: Dict[str, asyncio.Task] = {}
        self.runner = PlanRunner(self, IntentRouter(self._classify))

    # --- requests from the owner ------------------------------------------------------------------
    def start(self, text: str) -> Run:
        run = self._answered(text) or Run(text)
        self.runs[run.id] = run
        while len(self.runs) > KEEP_RUNS:
            oldest = next((i for i in self.runs if i not in self._tasks), None)
            if oldest is None:
                break
            del self.runs[oldest]
        task = asyncio.get_running_loop().create_task(self.runner.handle(run.text, run))
        self._tasks[run.id] = task
        task.add_done_callback(lambda t: (self._tasks.pop(run.id, None), t.cancelled() or t.exception()))
        return run

    def _answered(self, text: str) -> Optional[Run]:
        """The earlier request again, when this only says which project was meant ("the AI club one")."""
        last = next(reversed(self.runs.values()), None)
        if last is None or last.state != "needs_input" or not last.choices \
                or time.time() - (last.finished_at or 0) > ANSWER_SECONDS or self.runner.router.is_action(text):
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
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # --- devices ----------------------------------------------------------------------------------
    async def offers(self) -> List[Offer]:
        """This device and every paired one, with live data from those that answer."""
        node, mesh = self.node, self.node.mesh
        peers = node.trust.list()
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
        if (done.get("result") or {}).get("running"):
            mesh.apps[task_id] = device_id
        return done

    async def submit(self, device_id: str, steps: List[Tuple[str, Dict[str, Any]]], *, project: Optional[str],
                     task_type: str) -> Dict[str, Any]:
        return await self.node.mesh.submit(device_id, [TaskStep(tool=t, arguments=a) for t, a in steps],
                                           project=project, task_type=task_type)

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

        return ModelOption(device_id, model, free_ram_mb=int(number(live.get("ram_available_mb")) or 0),
                           gpu_mb=int(number((caps.get("gpu") or {}).get("memory_mb")) or 0),
                           ram_mb=int(number(stats.get("ram_mb")) or 0) or None,
                           tokens_per_second=number(stats.get("tokens_per_second")),
                           idle_seconds=number(stats.get("idle_seconds")), **fields)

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

    def _classify(self, text: str) -> Optional[str]:
        """Ask the quickest model on this device for a label. Runs in a worker thread."""
        choice = choose_model("classify", self._own_options(self.node.live_status(), self.node.capabilities()))
        if choice.option is None:
            return None
        answer = self.node.runtime.generate([{"role": "system", "content": CLASSIFY_PROMPT},
                                             {"role": "user", "content": text}], choice.option.model,
                                            temperature=0, num_predict=12, num_ctx=1024)
        words = answer.split()
        return words[0].strip(".:\"'`*") if words else None

    async def generate(self, option: ModelOption, messages: List[Dict[str, str]]) -> str:
        if option.local:
            return await asyncio.to_thread(self.node.runtime.generate, messages, option.model)
        return await self.node.mesh.generate(option.device_id, messages, option.model)

    async def converse(self, option: ModelOption, text: str) -> str:
        if not option.local:
            return await self.node.mesh.ask(option.device_id, text)
        result = await asyncio.to_thread(self.node.runtime.engine().respond, "control", text)
        if not result.ok:
            raise RuntimeError(result.error or "no model answered")
        return result.content

    # --- memory -----------------------------------------------------------------------------------
    async def remember(self, text: str) -> str:
        return (await asyncio.to_thread(self.node.runtime.learning.learn, text)).content

    async def recall(self, query: str) -> List[str]:
        """Memories that share a meaningful word with the question. The search itself always returns its nearest
        entries, however far they are, and "I remember..." must not be said about those."""
        hits = await asyncio.to_thread(self.node.runtime.memory.search, query, 10)
        wanted = _stems(query)
        return [h.content for h in hits if wanted & _stems(h.content)][:5]

    def log(self, event: str, run_id: str, detail: Dict[str, Any]) -> None:
        logger.info("%s %s: %s", run_id, event, detail)
        self.node.gate.audit.record(event, task_id=run_id, requester="this device", detail=detail)
