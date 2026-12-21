"""A complete, independent JARVIS node: one per device, no hub required.

    python -m agent.jarvis_agent.node run [--port 47470] [--control-port 47471] [--no-discovery]

Owns: device identity, trust store, task executor (allowlist / approvals /
cancel / process-tree kill / dedupe / concurrency), peer mesh, LAN discovery,
its own model (IntelligenceRuntime) and learning pipeline.

Local apps (desktop, Android, CLI) drive their own node through the control
API on 127.0.0.1, authenticated with a random token in `<data>/control.token`
(mode 0600). The control API never listens on a network interface: remote
devices only ever reach a node through the authenticated, encrypted mesh.

The optional hub client (`agent.jarvis_agent.core.client`) can run alongside
for compatibility; nothing here depends on it.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hmac
import json
import logging
import os
import re
import secrets
import signal
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from agent.jarvis_agent.assistant import Assistant
from agent.jarvis_agent.coding.sandbox import Rules, bubblewrap
from agent.jarvis_agent.core.executor import DISPATCHABLE_TOOLS, TaskExecutor
from agent.jarvis_agent.core.ledger import TaskLedger
from agent.jarvis_agent.model_setup import SetupError, SetupJobs, overview
from mesh import Discovery, MeshError, PeerNode, sign_approval
from mesh import protocol as P
from mesh.node import QUEUE_SECONDS, PeerUnavailable
from security.audit import AuditLog
from security.auto_approval import AutoApprovalRefused, refuse_if_configured
from security.gate import PolicyGate
from security.identity import DeviceIdentity, PublicIdentity, fingerprint
from security.pairing import PairingError, short_auth_string
from security.pin import HashedPinVerifier, PinHashError, hash_pin, require_pin_hash
from security.policy import LOCAL_FILE_NAME, PolicyEngine, PolicyError
from security.scopes import Scope, parse_scopes
from security.trust import TrustStore
from shared.protocols import ApprovalRequest, TaskStep

logger = logging.getLogger("jarvis.node")

_PROJECT_NAME = re.compile(r"[\w][\w .-]{0,99}")
DEFAULT_APP_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000,tauri://localhost,http://tauri.localhost"


def default_data_dir() -> Path:
    return Path(os.getenv("JARVIS_NODE_DIR", Path.home() / ".jarvis" / "node"))


def known_timezone(name: Any) -> bool:
    try:
        return isinstance(name, str) and bool(name) and ZoneInfo(name) is not None
    except (ValueError, OSError, ZoneInfoNotFoundError):
        return False


class JarvisNode:
    def __init__(self, data_dir: Optional[Path] = None, *, name: Optional[str] = None, port: int = P.DEFAULT_MESH_PORT,
                 host: str = "0.0.0.0", discovery: bool = True,
                 runtime=None, work_dir: Optional[Path] = None, hub: Optional[bool] = None):
        import platform
        import socket

        self.data_dir = Path(data_dir or default_data_dir())
        refuse_if_configured(self.data_dir / LOCAL_FILE_NAME, self.data_dir / "config.json")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.data_dir, 0o700)
        self.name = name or os.getenv("JARVIS_DEVICE_NAME") or f"{socket.gethostname()} ({platform.system()})"
        self.identity = DeviceIdentity.load_or_create(self.data_dir / "keys", self.name)
        self.trust = TrustStore(self.data_dir / "trust.db")
        self.pin_verifier = HashedPinVerifier(self._load_pin_hash())
        self.gate = PolicyGate(
            PolicyEngine(local_file=self.data_dir / LOCAL_FILE_NAME, protected_dirs=[self.data_dir]),
            AuditLog(self.data_dir / "audit.db"), pin_verifier=self.pin_verifier, device_id=self.identity.device_id)
        self.executor = TaskExecutor(work_dir=work_dir or Path.home(), gate=self.gate,
                                     ledger=TaskLedger(self.data_dir / "tasks.db"),
                                     workspaces=self._worktrees_dir())
        self.executor.on_challenge = self._on_local_challenge
        self.executor.on_challenge_closed = self._on_local_challenge_closed
        self.executor.projects = self.projects
        self.executor.project_rules = self.project_rules
        self._runtime_lock = threading.Lock()
        self._projects_lock = threading.Lock()
        self._peer_projects: Dict[str, List[str]] = {}  # as last written to memory
        self._local_prompts: set = set()
        self._runtime = runtime
        self.discovery_enabled = discovery
        self.discovery: Optional[Discovery] = None
        self.challenges: Dict[str, Dict[str, Any]] = {}  # approval_id -> challenge (+ future)
        self.mesh = PeerNode(self.identity, self.trust, host=host, port=port, executor=self.executor,
                             chat_handler=self._peer_chat, generate_handler=self._peer_generate,
                             on_advert=self._on_advert, capabilities=self.capabilities,
                             queue_path=self.data_dir / "queue.db",
                             memory_export=self._memory_export, memory_apply=self._memory_apply,
                             live_status=self.live_status, estop_path=self.data_dir / "estop.json")
        self.mesh.approval_handler = self._on_challenge
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.auto_memory_sync, self.sync_delay_s = True, 0.5
        self._memory_locks: Dict[str, asyncio.Lock] = {}
        self._sync_waiting: set = set()
        self._sync_tasks: set = set()
        self.mesh.on_connected = self._sync_soon
        self.control_token = self._load_token()
        # Optional hub compatibility: on when asked, or when a hub is configured in the environment.
        self.hub_enabled = hub if hub is not None else bool(os.getenv("JARVIS_BRAIN_WS_URL")
                                                           and os.getenv("JARVIS_CLUSTER_SECRET"))
        self.hub = None
        self._hub_task: Optional[asyncio.Task] = None
        self.settings = self._load_settings()
        self.assistant = Assistant(self)
        self.model_jobs = SetupJobs(lambda: self.runtime, self.gate)

    def _worktrees_dir(self) -> Path:
        """Outside the data folder, which no task may touch, and separate for every node on this computer."""
        cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        return cache / "jarvis" / "worktrees" / self.identity.device_id

    # --- components -------------------------------------------------------------
    @property
    def runtime(self):
        with self._runtime_lock:
            if self._runtime is None:
                from intelligence.runtime import IntelligenceRuntime

                self._runtime = IntelligenceRuntime(self.data_dir / "intelligence", verified_only=True,
                                                    device_id=self.identity.device_id)
            return self._runtime

    def _load_token(self) -> str:
        path = self.data_dir / "control.token"
        if path.exists():
            return path.read_text().strip()
        token = secrets.token_urlsafe(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(token)
        return token

    # --- owner PIN --------------------------------------------------------------
    def _load_settings(self) -> Dict[str, Any]:
        """The owner's choices for this device."""
        saved: Any = {}
        try:
            saved = json.loads((self.data_dir / "settings.json").read_text())
        except (OSError, ValueError):
            pass
        saved = saved if isinstance(saved, dict) else {}
        zone = saved.get("timezone")
        return {"task_history": saved.get("task_history") is True, "timezone": zone if known_timezone(zone) else None}

    def change_settings(self, **changes: Any) -> Dict[str, Any]:
        if "timezone" in changes and changes["timezone"] and not known_timezone(changes["timezone"]):
            raise ValueError(f"unknown timezone '{changes['timezone']}'; use a name like Asia/Kolkata")
        self.settings = {**self.settings, **changes}
        tmp = self.data_dir / "settings.json.tmp"
        tmp.write_text(json.dumps(self.settings, indent=2))
        os.replace(tmp, self.data_dir / "settings.json")
        self.gate.audit.record("settings", tool="change_settings", requester="this device", detail=changes)
        return self.settings

    def _load_pin_hash(self) -> Optional[str]:
        path = self.data_dir / "pin.hash"
        if os.getenv("JARVIS_OWNER_PIN_HASH"):
            return require_pin_hash(os.environ["JARVIS_OWNER_PIN_HASH"], "JARVIS_OWNER_PIN_HASH")
        return require_pin_hash(path.read_text().strip(), str(path)) if path.exists() else None

    def set_pin(self, new: str, current: str = "") -> bool:
        """Set the owner PIN for actions on this device. Changing it needs the current one."""
        if os.getenv("JARVIS_OWNER_PIN_HASH"):
            raise ValueError("the PIN is set by JARVIS_OWNER_PIN_HASH on this device")
        if self.pin_verifier.pin_hash and not self.pin_verifier.verify("local", current):
            self.gate.audit.record("settings", tool="set_pin", requester="this device",
                                   outcome="refused: current PIN missing, wrong or locked")
            return False
        encoded = hash_pin(new)
        tmp = self.data_dir / "pin.hash.tmp"
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as fh:
            fh.write(encoded)
        os.replace(tmp, self.data_dir / "pin.hash")
        self.pin_verifier.pin_hash = encoded
        self.gate.audit.record("settings", tool="set_pin", requester="this device", outcome="changed")
        return True

    def allow_project(self, path: str, pin: str) -> Optional[List[str]]:
        """Let the tests of one project run without asking. Needs the PIN; None if it is wrong."""
        ok = self.pin_verifier.verify("local", pin)
        projects = self.gate.engine.allow_project(path) if ok else None
        self.gate.audit.record("settings", tool="allow_project", requester="this device", detail=path,
                               outcome="changed" if ok else "refused: PIN missing, wrong or locked")
        return projects

    def _all_project_rules(self) -> Dict[str, Any]:
        try:
            saved = json.loads((self.data_dir / "project_rules.json").read_text())
        except (OSError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def project_rules(self, folder: Path) -> Rules:
        """What the owner allows the commands of one project. Strict when nothing was set."""
        return Rules.load(self._all_project_rules().get(str(Path(folder).resolve())))

    def set_project_rules(self, name: str, pin: str, *, network_in_tests: bool, memory_mb: Optional[int]) -> bool:
        """Needs the PIN, because it loosens the isolation of the project's commands. False if the PIN is wrong."""
        folder = self.projects().get(name)
        if folder is None:
            raise ValueError(f"project '{name}' is not known on this device")
        rules = {"network_in_tests": network_in_tests, "memory_mb": memory_mb}
        if Rules.load(rules) != Rules(network_in_tests, memory_mb):
            raise ValueError("memory_mb must be at least 128")
        ok = self.pin_verifier.verify("local", pin)
        if ok:
            tmp = self.data_dir / "project_rules.json.tmp"
            tmp.write_text(json.dumps({**self._all_project_rules(), str(folder.resolve()): rules}, indent=2))
            os.replace(tmp, self.data_dir / "project_rules.json")
        self.gate.audit.record("settings", tool="project_rules", requester="this device", detail={"project": name, **rules},
                               outcome="changed" if ok else "refused: PIN missing, wrong or locked")
        return ok

    # --- projects on this device ----------------------------------------------------
    def projects(self) -> Dict[str, Path]:
        """Name -> folder: projects the owner registered, and those whose tests may run without asking."""
        try:
            known = json.loads((self.data_dir / "projects.json").read_text())
        except (OSError, ValueError):
            known = {}
        found = {p.name: p for p in self.gate.engine.projects}
        found.update({name: Path(path) for name, path in known.items()})
        return {name: path for name, path in sorted(found.items()) if path.is_dir()}

    def add_project(self, path: str) -> str:
        """Make a project known by its folder name. This gives no permission to run anything in it."""
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("no such folder")
        current = self.projects()
        if current.get(root.name, root) != root:
            raise ValueError(f"another project is already called '{root.name}'")
        current[root.name] = root
        tmp = self.data_dir / "projects.json.tmp"
        tmp.write_text(json.dumps({n: str(p) for n, p in current.items()}, indent=2))
        os.replace(tmp, self.data_dir / "projects.json")
        return root.name

    def capabilities(self) -> Dict[str, Any]:
        """What this device can do, as sent to paired devices that may see its status (`CapabilityAdvert`)."""
        import psutil

        from intelligence.hardware import detect

        hw = detect()
        models = self._runtime.usable_models() if self._runtime is not None else {}
        return {
            "name": self.name, "os": hw.os, "os_name": hw.os_name, "tools": sorted(DISPATCHABLE_TOOLS), "projects": list(self.projects()),
            "available_models": list(models), "model_stats": models,
            "cpu": {"arch": hw.arch, "cores": hw.cpu_cores, "percent": psutil.cpu_percent()},
            "ram": {"total_mb": hw.ram_total_mb, "available_mb": hw.ram_available_mb},
            "gpu": {"memory_mb": hw.best_gpu_memory_mb} if hw.best_gpu_memory_mb else None,
            "battery": None if hw.battery_percent is None else {"percent": hw.battery_percent,
                                                                "on_ac_power": hw.on_ac_power},
        }

    def live_status(self) -> Dict[str, Any]:
        from intelligence.hardware import detect

        hw = detect()
        return {"ram_available_mb": hw.ram_available_mb, "vram_free_mb": hw.free_gpu_memory_mb, "battery_percent": hw.battery_percent,
                "on_ac_power": hw.on_ac_power, "max_temp_c": hw.max_temp_c,
                "running_tasks": len(self.executor.running_tasks),
                # With the free memory, because it explains it: a loaded model has already taken its share.
                "loaded_models": self._runtime.loaded_models() if self._runtime is not None else {}}

    # --- memory sync (shared memories only; scopes enforced by the mesh) ---------------------------
    def _memory_export(self, peer_id: str, have: Any) -> Dict[str, Any]:
        events, more = self.runtime.memory.missing_events(have)
        return {"events": events, "more": more, "have": self.runtime.memory.have()}

    def _memory_apply(self, peer_id: str, events: List[Any]) -> Dict[str, int]:
        from intelligence.learning import refuse_synced

        stats = self.runtime.memory.apply_events(events, peer_id, refuse_synced)
        if stats["new"] and self._loop is not None:  # others may be connected to this device only
            self._loop.call_soon_threadsafe(self.memory_changed, peer_id)
        return stats

    async def sync_memory(self, peer_id: str, *, pull: bool = True, push: bool = True) -> Dict[str, Any]:
        """Exchange shared memory with one peer until neither has anything new for the other."""
        async with self._memory_locks.setdefault(peer_id, asyncio.Lock()):
            memory = (await asyncio.to_thread(lambda: self.runtime)).memory  # the first use opens the models
            out: Dict[str, Any] = {"pulled": 0, "pushed": 0, "refused": 0, "error": None}
            while True:
                page = await self.mesh.pull_memory(peer_id, await asyncio.to_thread(memory.have))
                if not pull:
                    break
                stats = await asyncio.to_thread(self._memory_apply, peer_id, page["events"])
                out["pulled"] += stats["new"]
                out["refused"] += stats["refused"]
                if not page.get("more") or not stats["new"] + stats["refused"]:
                    break
            theirs = page.get("have")
            while push:
                events, more = await asyncio.to_thread(memory.missing_events, theirs)
                if not events:
                    break
                try:
                    stats = await self.mesh.push_memory(peer_id, events)
                except PeerUnavailable:
                    raise
                except (MeshError, asyncio.TimeoutError) as exc:
                    out["error"] = str(exc)  # e.g. it does not let us write its memory; what we got still counts
                    break
                out["pushed"] += stats.get("new", 0)
                if not more or not stats.get("new"):
                    break
                theirs = (await self.mesh.pull_memory(peer_id, await asyncio.to_thread(memory.have))).get("have")
            return out

    def _sync_soon(self, peer_id: str) -> None:
        """After a new connection or a change here. Only as far as the owner lets that device read or write memory."""
        peer = self.trust.get(peer_id)
        if not self.auto_memory_sync or peer is None:
            return
        pull, push = peer.has_scope(Scope.MEMORY_WRITE), peer.has_scope(Scope.MEMORY_READ)
        if not (pull or push) or peer_id in self._sync_waiting:
            return

        async def sync() -> None:
            await asyncio.sleep(self.sync_delay_s)  # several changes in a row go together
            self._sync_waiting.discard(peer_id)
            try:
                await self.sync_memory(peer_id, pull=pull, push=push)
            except (MeshError, asyncio.TimeoutError) as exc:
                logger.info("Memory not synced with %s: %s", peer_id, exc)  # again with the next connection
                if isinstance(exc, PeerUnavailable) and self.mesh.is_connected(peer_id):
                    self._sync_soon(peer_id)  # there is one already, by another way
            except Exception:  # noqa: BLE001
                logger.exception("Memory sync with %s failed", peer_id)

        self._sync_waiting.add(peer_id)
        task = asyncio.get_running_loop().create_task(sync())
        self._sync_tasks.add(task)
        task.add_done_callback(self._sync_tasks.discard)

    def memory_changed(self, by: Optional[str] = None) -> None:
        for peer_id in self.mesh.connected_peers():
            if peer_id != by:
                self._sync_soon(peer_id)

    def _peer_chat(self, peer_id: str, message: str) -> str:
        """A peer asks this device's model. No tools: remote chat can never act on this device."""
        result = self.runtime.engine(device_context=f"Question from paired device {peer_id}.").respond(
            f"peer-{peer_id}", message)
        if not result.ok:
            raise RuntimeError(result.error or "model unavailable")
        return result.content

    def _peer_generate(self, peer_id: str, messages: List[Dict[str, str]], model: Optional[str],
                       think: Optional[bool] = None, **limits: int) -> str:
        """Write text for a step of a peer's plan: no tools, no memory, nothing kept."""
        return self.runtime.generate(messages, model, think, **limits)

    # --- which project is on which device ------------------------------------------------------------
    def _on_advert(self, peer_id: str, advert: Dict[str, Any]) -> None:
        if self._peer_projects.get(peer_id) != advert["projects"]:
            self._peer_projects[peer_id] = advert["projects"]
            asyncio.get_running_loop().run_in_executor(None, self._remember_latest, peer_id)

    def _remember_latest(self, peer_id: str) -> None:
        with self._projects_lock:  # adverts in quick succession: whichever thread is last writes the newest list
            if peer_id in self._peer_projects:
                self._remember_projects(peer_id, self._peer_projects[peer_id])

    def _remember_projects(self, peer_id: str, projects: List[str]) -> None:
        """Keep in memory where projects are, so a task can be queued for a device that is offline later."""
        from intelligence.learning import looks_like_injection

        try:
            memory, peer = self.runtime.memory, self.trust.get(peer_id)
            known = {r.provenance.get("project"): r.id for r in self._project_memories(peer_id)}
            for project in set(projects) - set(known):
                if peer is not None and _PROJECT_NAME.fullmatch(project) and not looks_like_injection(project):
                    memory.add(f"Project {project} is on {peer.identity.name}.", kind="project", source="device_advert",
                               key=f"project_location.{peer_id}.{project}",
                               provenance={"device_id": peer_id, "project": project})
            for project in set(known) - set(projects):
                memory.delete(known[project])
        except Exception:  # noqa: BLE001 - only means offline devices are known less well
            self._peer_projects.pop(peer_id, None)  # try again with the next advert
            logger.exception("Could not remember the projects of %s", peer_id)

    def _project_memories(self, peer_id: str) -> list:
        return [r for r in self.runtime.memory.list(kind="project", limit=1000)
                if r.source == "device_advert" and r.provenance.get("device_id") == peer_id]

    def remembered_capabilities(self, peer_id: str) -> Dict[str, Any]:
        """What is still known about a device that has not connected since this node started."""
        peer = self.trust.get(peer_id)
        return {"projects": sorted(r.provenance["project"] for r in self._project_memories(peer_id)),
                "sent_at": (peer.last_seen if peer else None) or 0}

    def _on_local_challenge(self, request: ApprovalRequest) -> None:
        """A task on this device needs approval: the owner may also answer on this device's own screen."""
        async def prompt() -> None:
            while True:
                decision = await self._on_challenge(self.identity.device_id, request.model_dump(mode="json"))
                if decision is None:
                    return
                approved, pin = decision
                ok, problem = await self.executor.answer(self.identity.public,
                                                         sign_approval(self.identity, request, approved, pin))
                if ok or self.executor.open_request(request.approval_id) is None:
                    return
                request.error = problem

        task = asyncio.get_running_loop().create_task(prompt())
        self._local_prompts.add(task)
        task.add_done_callback(self._local_prompts.discard)

    def _on_local_challenge_closed(self, approval_id: str) -> None:
        entry = self.challenges.get(approval_id)
        if entry is not None and not entry["future"].done():
            entry["future"].set_result(None)

    async def _on_challenge(self, executor_id: str, challenge: Dict[str, Any]) -> Optional[tuple]:
        """Show an approval on this device's screen (control API) until it is answered or expires."""
        fut = asyncio.get_running_loop().create_future()
        approval_id = str(challenge.get("approval_id"))
        if approval_id in self.challenges:
            return None  # sent again after a reconnect; it is on the screen already
        self.assistant.store.asked(challenge)
        self.challenges[approval_id] = {"challenge": challenge, "executor": executor_id, "future": fut,
                                        "received_at": time.time()}
        try:
            decision = await asyncio.wait_for(fut, max(0.0, float(challenge.get("expires_at") or 0) - time.time()))
            self.assistant.store.answered(approval_id, "answered elsewhere or withdrawn" if decision is None else
                                          "approved" if decision[0] else "declined")
            return decision
        except asyncio.TimeoutError:
            self.assistant.store.answered(approval_id, "not answered")
            return None
        finally:
            self.challenges.pop(approval_id, None)

    # --- lifecycle --------------------------------------------------------------
    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        await asyncio.to_thread(self.executor.workspaces.recover,
                                self.assistant.store.fix_copies(self.identity.device_id))
        await self.mesh.start()
        for peer in self.trust.list():
            if peer.address:
                self.mesh.dial(peer.device_id)
        if self.discovery_enabled:
            self.discovery = Discovery(self.identity.device_id, self.name, self.mesh.port,
                                       on_peer=self._on_discovered)
            try:
                await self.discovery.start()
            except OSError as exc:
                logger.warning("LAN discovery unavailable: %s", exc)
                self.discovery = None
        if self.hub_enabled:
            self._start_hub()
        self.assistant.resume()
        logger.warning("JARVIS node %s (%s) up: mesh port %s, fingerprint %s", self.name, self.identity.device_id,
                       self.mesh.port, fingerprint(self.identity.signing_key))

    def _start_hub(self) -> None:
        """Connect to a hub as well (compatibility). Runs beside the mesh with the same identity and executor;
        an unreachable hub only means background reconnect attempts, never a degraded node."""
        from agent.jarvis_agent.core.client import DeviceAgentDaemon
        from agent.jarvis_agent.core.config import get_agent_config

        config = get_agent_config()
        if not config.cluster_secret:
            logger.warning("Hub compatibility requested but JARVIS_CLUSTER_SECRET is not set; staying hubless.")
            return
        self.hub = DeviceAgentDaemon(config=config, identity=self.identity, executor=self.executor,
                                     hub_keys=self.data_dir / "hubs.json")
        self._hub_task = asyncio.create_task(self.hub.run(), name="hub-client")

    def _on_discovered(self, found) -> None:
        if self.trust.get(found.device_id) is not None:
            self.mesh.dial(found.device_id, found.address)

    async def stop(self) -> None:
        await self.assistant.stop()
        for task in [*self._local_prompts, *self._sync_tasks]:
            task.cancel()
        if self.hub is not None:
            self.hub.running = False
        if self._hub_task is not None:
            self._hub_task.cancel()
            try:
                await self._hub_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - shutting down
                pass
        if self.discovery:
            await self.discovery.stop()
        self.executor.closing = True
        self.executor.emergency_stop()
        await self.mesh.stop()

    # --- operations used by the control API and apps ------------------------------
    def status(self) -> Dict[str, Any]:
        return {
            "device_id": self.identity.device_id,
            "name": self.name,
            "fingerprint": fingerprint(self.identity.signing_key),
            "mesh_port": self.mesh.port,
            "estop": self.mesh.estop_state,
            "hub": {"enabled": self.hub is not None, "connected": bool(self.hub and self.hub.auth_token)},
            "running_tasks": sorted(self.executor.running_tasks),
            "pending_approvals": len(self.pending_approvals()),
            "peers_connected": self.mesh.connected_peers(),
            "discovered": [{"device_id": d.device_id, "name": d.name, "address": d.address}
                           for d in (self.discovery.peers.values() if self.discovery else [])],
        }

    def peers(self) -> List[Dict[str, Any]]:
        out = []
        for p in self.trust.list(include_revoked=True):
            out.append({"device_id": p.device_id, "name": p.identity.name, "scopes": sorted(s.value for s in p.scopes),
                        "revoked": p.revoked, "address": p.address, "last_seen": p.last_seen,
                        "connected": self.mesh.is_connected(p.device_id),
                        "capabilities": self.mesh.remote_capabilities.get(p.device_id, {}),
                        "sas": short_auth_string(self.identity.public, p.identity)})
        return out

    def create_pair_offer(self, scopes: List[str]) -> Dict[str, Any]:
        offer = self.mesh.pairing.create_offer(scopes=parse_scopes(scopes) if scopes else None)
        return {"code": offer.code, "expires_at": offer.expires_at, "scopes": sorted(s.value for s in offer.scopes),
                "qr": offer.qr_payload(address=None)}

    async def join(self, address: str, code: str, issuer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ident = PublicIdentity.from_dict(issuer) if issuer else None
        peer = await self.mesh.pair_with(address, code, issuer=ident)
        self.mesh.dial(peer.device_id, address)
        return {"device_id": peer.device_id, "name": peer.identity.name,
                "sas": short_auth_string(self.identity.public, peer.identity)}

    async def revoke(self, device_id: str) -> bool:
        revoked = self.trust.revoke(device_id)
        await self.mesh.disconnect(device_id, "revoked")
        return revoked

    def set_scopes(self, device_id: str, scopes: List[str]) -> bool:
        return self.trust.set_scopes(device_id, parse_scopes(scopes))

    def decide(self, approval_id: str, approved: bool, pin: Optional[str] = None) -> bool:
        entry = self.challenges.get(approval_id)
        if entry is None or entry["future"].done():
            return False
        entry["future"].set_result((approved, pin))
        return True

    def pending_approvals(self) -> List[Dict[str, Any]]:
        return [{"approval_id": k, "executor": v["executor"], "received_at": v["received_at"],
                 **{f: v["challenge"].get(f) for f in ("task_id", "tool_name", "description", "payload", "risk_level", "origin",
                                                      "expires_at", "error")}}
                for k, v in self.challenges.items()
                if v["executor"] != self.identity.device_id or self.executor.open_request(k) is not None]


# --- control API (127.0.0.1 only) ---------------------------------------------------------------

class Offer(BaseModel):
    scopes: List[str] = []

class Join(BaseModel):
    address: str
    code: str
    issuer: Optional[Dict[str, Any]] = None

class Scopes(BaseModel):
    scopes: List[str]

class Decision(BaseModel):
    approved: bool
    pin: Optional[str] = Field(default=None, repr=False)  # typed on the screen, for CONFIRM_PIN actions

class NewPin(BaseModel):
    pin: str = Field(min_length=4, max_length=64, repr=False)
    current: str = Field(default="", repr=False)

class KnownProject(BaseModel):
    path: str

class ProjectRules(BaseModel):
    network_in_tests: bool = False
    memory_mb: Optional[int] = None  # None: half of this device's memory, at most 8 GB
    pin: str = Field(repr=False)

class AllowProject(BaseModel):
    path: str
    pin: str = Field(repr=False)

class Assist(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    wait_seconds: float = Field(default=0, ge=0, le=300)  # return earlier than the end; poll /runs/{id} after that

class Feedback(BaseModel):
    good: bool
    note: str = Field(default="", max_length=500)

class SettingsChange(BaseModel):
    task_history: bool = False  # only what is sent is changed
    timezone: Optional[str] = None  # of the owner, like Asia/Kolkata; None: that of this device

class Repeat(BaseModel):
    again: bool

class Ask(BaseModel):
    message: str
    device: Optional[str] = None  # None = this device's own model

class Delegate(BaseModel):
    device: Optional[str] = None  # None = the most suitable connected device
    tool: str
    arguments: Dict[str, Any]
    timeout_seconds: int = 600
    project: Optional[str] = None  # name of a project on the target device
    expires_in_seconds: float = Field(default=QUEUE_SECONDS, gt=0)  # how long to wait for an offline device

class Learn(BaseModel):
    content: str
    key: Optional[str] = None
    share: bool = False  # sync to the owner's other paired devices that hold memory scopes

class Resolve(BaseModel):
    content: str = Field(min_length=1, max_length=4000)

class Share(BaseModel):
    share: bool

class EStop(BaseModel):
    active: bool = True

class Switch(BaseModel):
    model: str
    backend: str = "ollama"

class Install(BaseModel):
    package_dir: str
    quant: Optional[str] = None

class Upgrade(BaseModel):
    model: str
    pin: str = Field(default="", repr=False)

class SetUp(BaseModel):
    model: str
    download: bool = True  # False: only check a model that is installed already



def build_control_app(node: JarvisNode):
    from fastapi import Depends, FastAPI, Header, HTTPException

    def auth(authorization: str = Header(default="")) -> None:
        token = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(token, node.control_token):
            raise HTTPException(401, "bad control token")

    app = FastAPI(title="JARVIS node control", dependencies=[Depends(auth)], docs_url=None, redoc_url=None)
    # Only this device's own app origins may call from a browser context; the token is still required.
    from fastapi.middleware.cors import CORSMiddleware

    origins = [o.strip() for o in os.getenv("JARVIS_NODE_ALLOWED_ORIGINS", DEFAULT_APP_ORIGINS).split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "Content-Type"], allow_credentials=False)

    @app.get("/status")
    def status():
        return node.status()

    @app.get("/peers")
    def peers():
        return node.peers()

    @app.post("/pair/offer")
    def offer(req: Offer):
        try:
            return node.create_pair_offer(req.scopes)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/pair/join")
    async def join(req: Join):
        try:
            return await node.join(req.address, req.code, req.issuer)
        except (PairingError, MeshError, OSError) as exc:
            raise HTTPException(400, f"pairing failed: {exc}") from exc

    @app.post("/peers/{device_id}/revoke")
    async def revoke(device_id: str):
        return {"revoked": await node.revoke(device_id)}

    @app.post("/peers/{device_id}/scopes")
    def scopes(device_id: str, req: Scopes):
        try:
            return {"updated": node.set_scopes(device_id, req.scopes)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/approvals")
    def approvals():
        return node.pending_approvals()

    @app.post("/approvals/{approval_id}")
    def decide(approval_id: str, req: Decision):
        if not node.decide(approval_id, req.approved, req.pin):
            raise HTTPException(404, "no such pending approval")
        return {"ok": True}

    @app.post("/pin")
    def set_pin(req: NewPin):
        try:
            if not node.set_pin(req.pin, req.current):
                raise HTTPException(403, "the current PIN is missing, wrong or locked")
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True}

    @app.get("/policy")
    def policy():
        eng = node.gate.engine
        return {"version": eng.version, "operations": eng.operations, "tools": eng.tools,
                "projects": [str(p) for p in eng.projects], "safe_apps": sorted(eng.safe_apps),
                "pin_set": bool(node.pin_verifier.pin_hash)}

    @app.post("/policy/projects")
    def allow_project(req: AllowProject):
        try:
            projects = node.allow_project(req.path, req.pin)
        except PolicyError as exc:
            raise HTTPException(400, str(exc)) from exc
        if projects is None:
            raise HTTPException(403, "PIN missing, wrong or locked")
        return {"projects": projects}

    @app.get("/audit")
    def audit(limit: int = 100, task_id: Optional[str] = None):
        return {"entries": node.gate.audit.entries(max(1, min(limit, 1000)), task_id),
                "first_bad_entry": node.gate.audit.verify()}

    @app.post("/estop")
    async def estop(req: EStop):
        return await node.mesh.emergency_stop(req.active)

    @app.post("/delegate")
    async def delegate(req: Delegate):
        try:
            if req.device is None:
                return await node.mesh.delegate_best(req.tool, req.arguments, timeout_seconds=req.timeout_seconds)
            if not node.mesh.is_connected(req.device):  # keep it for later and say so
                return await node.mesh.submit(req.device, [TaskStep(tool=req.tool, arguments=req.arguments)],
                                              project=req.project, timeout_seconds=req.timeout_seconds,
                                              expires_in=req.expires_in_seconds)
            return await node.mesh.delegate(req.device, req.tool, req.arguments, project=req.project,
                                            timeout_seconds=req.timeout_seconds)
        except MeshError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/tasks")
    def tasks(limit: int = 50):
        return node.mesh.queue.entries(max(1, min(limit, 500)))

    @app.post("/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str):
        return {"cancelled": await node.mesh.cancel_delegated(task_id)}

    @app.get("/control")
    def control():
        """Approval answers, cancellations and emergency stops for other devices, and whether each device did it."""
        names = {p.device_id: p.identity.name for p in node.trust.list(include_revoked=True)}
        return [{**e, "device_name": names.get(e["device"], e["device"])} for e in node.mesh.control.entries()]

    @app.get("/projects")
    def projects():
        return {name: str(path) for name, path in node.projects().items()}

    @app.post("/projects")
    def add_project(req: KnownProject):
        try:
            return {"name": node.add_project(req.path)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/projects/rules")
    def project_rules():
        """How project commands are kept apart from the rest of this device."""
        program, why = bubblewrap()
        return {"isolated": program is not None, "why_not": why or None,
                "projects": {name: asdict(node.project_rules(path)) for name, path in node.projects().items()}}

    @app.put("/projects/{name}/rules")
    def set_project_rules(name: str, req: ProjectRules):
        try:
            ok = node.set_project_rules(name, req.pin, network_in_tests=req.network_in_tests, memory_mb=req.memory_mb)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not ok:
            raise HTTPException(403, "PIN missing, wrong or locked")
        return {"ok": True}

    @app.post("/assist")
    async def assist(req: Assist):
        """Plan and carry out what the owner asked. Approvals appear under /approvals as usual."""
        run = node.assistant.start(req.text)
        await node.assistant.wait(run.id, req.wait_seconds)
        return run.to_dict()

    @app.get("/runs")
    def runs():
        return [r.to_dict() for r in reversed(list(node.assistant.runs.values()))]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str):
        if run_id not in node.assistant.runs:
            raise HTTPException(404, "unknown run")
        return node.assistant.runs[run_id].to_dict()

    @app.get("/runs/{run_id}/approvals")
    def run_approvals(run_id: str):
        return node.assistant.store.approvals(run_id)

    @app.post("/runs/{run_id}/feedback")
    def feedback(run_id: str, req: Feedback):
        if not node.assistant.feedback(run_id, req.good, req.note):
            raise HTTPException(404, "that task is not in the task history")
        return {"ok": True}

    @app.get("/history")
    def history(limit: int = 50):
        """Finished tasks, if the owner switched the history on."""
        return node.assistant.history()[:max(1, min(limit, 500))]

    @app.get("/settings")
    def settings():
        return node.settings

    @app.put("/settings")
    def change_settings(req: SettingsChange):
        try:
            return node.change_settings(**req.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/runs/{run_id}/repeat")
    async def repeat(run_id: str, req: Repeat):
        """Answer to a plan that asks whether a step that may already have run should run again."""
        if not node.assistant.decide_repeat(run_id, req.again):
            raise HTTPException(409, "this request is not waiting for that decision")
        return {"ok": True}

    @app.post("/runs/{run_id}/cancel")
    async def cancel_run(run_id: str):
        return {"cancelled": node.assistant.cancel(run_id)}

    @app.post("/chat")
    async def chat(req: Ask):
        if req.device:
            try:
                return {"reply": await node.mesh.ask(req.device, req.message), "device": req.device}
            except (MeshError, asyncio.TimeoutError) as exc:
                raise HTTPException(409, f"peer unavailable: {exc}") from exc
        result = await asyncio.to_thread(node.runtime.engine().respond, "control", req.message)
        return {"reply": result.content, "ok": result.ok, "error": result.error, "model": result.model,
                "device": node.identity.device_id}

    def change_memory(change: Callable[[Any], Any]) -> Any:
        from intelligence.learning import KnowledgeRejected

        try:
            return change(node.runtime.learning)
        except KnowledgeRejected as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/memory")
    async def learn(req: Learn):
        rec = await asyncio.to_thread(change_memory, lambda m: m.learn(req.content, key=req.key, share=req.share))
        node.memory_changed()
        return rec.to_dict()

    @app.get("/memory")
    def memories(limit: int = 100):
        return [{"id": r.id, "kind": r.kind, "key": r.key, "content": r.content, "source": r.source,
                 "share_scope": r.share_scope, "device": r.origin_device, "updated_at": r.updated_at}
                for r in node.runtime.memory.list(limit=max(1, min(limit, 500)))]

    @app.get("/memory/conflicts")
    def memory_conflicts():
        """Changed on two devices at once. One version is shown until the owner decides."""
        return node.runtime.memory.conflicts()

    @app.post("/memory/{memory_id}/resolve")
    async def resolve_memory(memory_id: str, req: Resolve):
        await asyncio.to_thread(change_memory, lambda m: m.resolve(memory_id, req.content))
        node.memory_changed()
        return {"ok": True}

    @app.post("/memory/{memory_id}/share")
    async def share_memory(memory_id: str, req: Share):
        new_id = await asyncio.to_thread(change_memory, lambda m: m.share(memory_id, req.share))
        node.memory_changed()
        return {"id": new_id}

    @app.delete("/memory/{memory_id}")
    async def forget_memory(memory_id: str):
        if not await asyncio.to_thread(node.runtime.learning.forget, memory_id):
            raise HTTPException(404, "unknown memory")
        node.memory_changed()
        return {"ok": True}

    @app.post("/peers/{device_id}/memory/sync")
    async def memory_sync(device_id: str):
        try:
            return await node.sync_memory(device_id)
        except (MeshError, asyncio.TimeoutError) as exc:
            raise HTTPException(409, f"memory sync failed: {exc}") from exc

    @app.get("/memory/search")
    def search(q: str, limit: int = 5):
        return [{"id": r.id, "content": r.content, "score": r.score, "source": r.source}
                for r in node.runtime.memory.search(q, limit=limit)]

    @app.get("/learning")
    def learning():
        return {"stats": node.runtime.learning.stats(), "pending": node.runtime.learning.candidates()}

    @app.post("/learning/{candidate_id}")
    def learning_decide(candidate_id: str, req: Decision):
        return {"ok": node.runtime.learning.decide(candidate_id, req.approved)}

    @app.get("/models")
    def models():
        return node.runtime.status()

    @app.get("/models/setup")
    def model_setup():
        """What can run models here, which one suits this device, and how far a download or check is."""
        return {**overview(node.runtime), "job": node.model_jobs.job}

    @app.post("/models/setup")
    def start_model_setup(req: SetUp):
        try:
            return node.model_jobs.start(req.model, download=req.download)
        except SetupError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/models/setup/cancel")
    def cancel_model_setup():
        return {"cancelled": node.model_jobs.cancel()}

    @app.post("/models/switch")
    def switch(req: Switch):
        """Prefer one of the checked stock models. A model of the owner's own making goes through /models/upgrade."""
        if f"{req.backend}:{req.model}" not in node.runtime.usable_stock():
            raise HTTPException(409, f"{req.model} was not checked on this device yet, or needs your approval first")
        return node.runtime.switch_model(req.model, backend=req.backend).to_dict()

    @app.post("/models/rollback")
    def rollback():
        from intelligence.registry import RegistryError

        try:
            return node.runtime.rollback().to_dict()
        except RegistryError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/models/discover")
    def discover():
        return node.runtime.discover()

    @app.get("/models/resources")
    def resources():
        return node.runtime.resources()

    @app.post("/models/install")
    def install(req: Install):
        from intelligence.models import ModelStoreError

        try:
            return node.runtime.install(Path(req.package_dir).expanduser(), quant=req.quant).to_dict()
        except ModelStoreError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/models/upgrade")
    def upgrade(req: Upgrade):
        """Activate a model of the owner's own making: only if it passed its checks, and with the PIN."""
        from agent.jarvis_agent.custom_model import NotReady, activate_with_pin
        from intelligence.registry import RegistryError

        try:
            return activate_with_pin(node.runtime, node.gate, req.model, lambda: req.pin)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (NotReady, RegistryError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/training")
    def training():
        from model_lab.progress import all_runs

        return all_runs()

    @app.get("/learning/conflicts")
    def learning_conflicts():
        return node.runtime.learning.conflicts()

    return app


async def serve_until_stopped(server, **options) -> None:
    """Run a uvicorn server and return after SIGINT or SIGTERM, so the caller can stop the node.

    uvicorn puts the earlier handlers back and raises the signal again when it has finished. The usual handlers
    would then end the process (SIGTERM) or cancel the shutdown (SIGINT) with project commands still running.
    """
    stops = (signal.SIGINT, signal.SIGTERM)
    main_thread = threading.current_thread() is threading.main_thread()
    earlier = {sig: signal.signal(sig, lambda *_: None) for sig in stops} if main_thread else {}
    try:
        await server.serve(**options)
    finally:
        for sig, handler in earlier.items():
            signal.signal(sig, handler)  # a second Ctrl+C ends a shutdown that hangs


def remove_port_file(node: JarvisNode, port: int) -> None:
    """Only this node's own entry: another node may have written the file since."""
    file = node.data_dir / "control.port"
    if file.exists() and file.read_text().strip() == str(port):
        file.unlink(missing_ok=True)


async def serve(node: JarvisNode, control_port: int) -> None:
    import uvicorn

    await node.start()
    (node.data_dir / "control.port").write_text(str(control_port))
    warm_up = asyncio.create_task(asyncio.to_thread(lambda: node.runtime))  # so other devices learn its models
    warm_up.add_done_callback(lambda t: t.cancelled() or t.exception())
    server = uvicorn.Server(uvicorn.Config(build_control_app(node), host="127.0.0.1", port=control_port,
                                          log_level="warning", lifespan="off"))
    try:
        await serve_until_stopped(server)
    finally:
        remove_port_file(node, control_port)
        await node.stop()


def stop_all(data_dir: Path, active: bool) -> int:
    """`jarvis-node stop-all`: cancel running and queued tasks on every device that can be reached."""
    import httpx

    try:
        port, token = (data_dir / "control.port").read_text().strip(), (data_dir / "control.token").read_text().strip()
        reply = httpx.post(f"http://127.0.0.1:{port}/estop", json={"active": active}, timeout=20,
                           headers={"Authorization": f"Bearer {token}"})
        reply.raise_for_status()
    except (OSError, httpx.HTTPError) as exc:
        print(f"Could not reach the JARVIS node on this device: {exc}")
        return 1
    print(f"this device: {'stopped' if active else 'running'}")
    for device, state in reply.json()["devices"].items():
        print(f"{device}: {state}")
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="jarvis-node")
    ap.add_argument("command", choices=["run", "id", "stop-all", "resume-all", "bench", "setup", "model"],
                    help="stop-all: emergency stop on every reachable device (the node must be running here); "
                         "setup: download the model that suits this device and check it; "
                         "bench: check what the installed models can do on this device; "
                         "model: install, check, activate or roll back a model of your own (docs/models.md)")
    ap.add_argument("models", nargs="*", help="bench: only these models, like qwen3:4b (default: all installed); "
                                              "model: install FILE | check NAME | activate NAME | rollback | list")
    ap.add_argument("--yes", action="store_true", help="setup: download without asking")
    ap.add_argument("--base", help="model install: the stock model it was made from, like Qwen/Qwen3-0.6B")
    ap.add_argument("--dataset", type=Path, help="model check: folder with other questions (test.jsonl)")
    ap.add_argument("--limit", type=int, help="model check: only the first so many questions of the full evaluation")
    ap.add_argument("--quick", action="store_true", help="bench: 30 tasks, under five minutes for each model")
    ap.add_argument("--on-battery", action="store_true", help="bench: also with a battery below 20%%")
    ap.add_argument("--allow-unisolated", action="store_true",
                    help="bench, setup, model check: where there is no sandbox, ask me whether code written by the model may run without one")
    ap.add_argument("--json", action="store_true", help="bench: print the whole result as JSON")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--name", help="of this device; model install: of the model")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=P.DEFAULT_MESH_PORT)
    ap.add_argument("--control-port", type=int, default=P.DEFAULT_MESH_PORT + 1)
    ap.add_argument("--no-discovery", action="store_true")
    ap.add_argument("--hub", action="store_true", default=None,
                    help="also connect to a hub (JARVIS_BRAIN_URL / JARVIS_BRAIN_WS_URL / JARVIS_CLUSTER_SECRET)")
    args = ap.parse_args(argv)
    if args.command in ("stop-all", "resume-all"):
        raise SystemExit(stop_all(args.data_dir or default_data_dir(), args.command == "stop-all"))
    if args.models and args.command not in ("bench", "model"):
        ap.error(f"'{args.command}' takes no model names")
    if args.command == "bench" and not args.quick:
        ap.error("only the quick bench is available: jarvis-node bench --quick")
    logging.basicConfig(level=logging.INFO if args.command == "run" else logging.WARNING,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    try:
        node = JarvisNode(args.data_dir, name=args.name if args.command != "model" else None, port=args.port, host=args.host,
                          discovery=not args.no_discovery, hub=args.hub)
    except (AutoApprovalRefused, PinHashError) as exc:
        raise SystemExit(str(exc)) from None
    if args.command == "id":
        print(f"{node.identity.device_id}  {node.name}  fingerprint {fingerprint(node.identity.signing_key)}")
        return
    if args.command in ("bench", "setup", "model"):
        from agent.jarvis_agent.bench import ask_in_terminal, bench_command
        from agent.jarvis_agent.custom_model import model_command
        from agent.jarvis_agent.model_setup import setup_command

        ask = ask_in_terminal if args.allow_unisolated else None
        if args.command == "bench":
            raise SystemExit(bench_command(node.runtime, node.gate, args.models, on_battery=args.on_battery, ask=ask,
                                           as_json=args.json))
        if args.command == "setup":
            raise SystemExit(setup_command(node.runtime, node.gate, yes=args.yes, ask=ask))
        raise SystemExit(model_command(node.runtime, node.gate, args.models, name=args.name, base=args.base,
                                       dataset=args.dataset, limit=args.limit, ask=ask,
                                       pin=lambda: getpass.getpass("Your JARVIS PIN: ")))
    asyncio.run(serve(node, args.control_port))


if __name__ == "__main__":
    main()


__all__ = ["JarvisNode", "build_control_app", "main", "Scope"]
