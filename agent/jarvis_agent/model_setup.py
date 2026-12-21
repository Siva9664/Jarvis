"""Getting the right model onto this device: what runs models here, which one suits it, download, then the quick check.

Only models from `intelligence.profiles` are offered. They come from Ollama's library, or, on a device without Ollama
but with JARVIS's own runtime, as one exact file whose checksum is known beforehand. Nothing is downloaded before the
owner has seen the size and agreed.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent.jarvis_agent.bench import CannotCheck, Progress, check_possible, quick_bench
from intelligence.hardware import detect
from intelligence.inference.base import CancelToken, InferenceCancelled, InferenceError
from intelligence.models import ModelStoreError, write_package
from intelligence.profiles import SPECS, GgufFile, StockModel, classify, shortfall, smaller
from intelligence.runtime import IntelligenceRuntime
from security.gate import Ask, PolicyGate

logger = logging.getLogger("jarvis.setup")
GET_OLLAMA = "https://ollama.com/download"
OFFERED = {m.tag: m for spec in SPECS.values() for m in spec.models}


class SetupError(RuntimeError):
    """What went wrong, for the owner."""


def find_runtime(runtime: IntelligenceRuntime) -> Dict[str, Any]:
    """What can run models on this device."""
    ollama, own = runtime.backends.get("ollama"), runtime.backends.get("gguf")
    if ollama is not None and ollama.available():
        version = getattr(ollama, "version", lambda: None)()
        return {"kind": "ollama", "name": f"Ollama {version or ''}".strip()}
    if own is not None and own.available():
        return {"kind": "gguf", "name": "JARVIS's own runtime (llama.cpp)"}
    return {"kind": None, "name": None, "help": f"Install Ollama from {GET_OLLAMA} and start it, then try again."}


def _installed_as(model: StockModel, details: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """"backend:name" of this model here, also when the same file was installed under another name."""
    if f"ollama:{model.tag}" in details:
        return f"ollama:{model.tag}"
    return next((name for name, d in details.items() if model.gguf and d.get("fingerprint") == model.gguf.sha256), None)


def overview(runtime: IntelligenceRuntime) -> Dict[str, Any]:
    """Everything the setup screen needs. Reads only."""
    hw, found = detect(), find_runtime(runtime)
    profile, details, checked = classify(hw), runtime.model_details(), runtime.verified_results()
    offers = []
    for model in SPECS[profile].models:
        file = model.gguf if found["kind"] == "gguf" else None
        if found["kind"] == "gguf" and file is None:
            continue
        name = _installed_as(model, details)
        offers.append({"model": model.tag, "about": model.about, "size_bytes": file.size if file else model.size,
                       "installed": name, "checked": name in checked,
                       "passed": checked[name]["passed"] if name in checked else []})
    missing = shortfall(profile, list(checked.values()))
    below = smaller(profile)
    return {
        "runtime": found, "profile": profile.value, "about": SPECS[profile].about, "offers": offers,
        "disk_free_gb": hw.disk_free_gb, "shortfall": missing,
        # A class is only a guess. If its models were checked and do not manage the work here, try the next smaller one.
        "try_smaller": [{"model": m.tag, "size_bytes": m.size} for m in SPECS[below].models]
        if missing and below and offers and all(o["checked"] for o in offers) else [],
        "others_checked": {m: r["passed"] for m, r in checked.items() if m not in {o["installed"] for o in offers}},
        "ready": any("chat" in r["passed"] for r in checked.values()),
    }


def _download(file: GgufFile, folder: Path, progress: Callable[[int, int], None], cancel: CancelToken) -> Path:
    """Fetch one file, continuing an earlier part of it."""
    import requests

    folder.mkdir(parents=True, exist_ok=True)
    part, final = folder / f"{file.file}.part", folder / file.file
    have = part.stat().st_size if part.exists() else 0
    if have > file.size:
        part.unlink()
        have = 0
    try:
        if have < file.size:
            with requests.get(file.url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True,
                              timeout=(10, 60)) as reply:
                reply.raise_for_status()
                if have and reply.status_code != 206:  # the server starts from the beginning
                    have = 0
                with part.open("ab" if have else "wb") as out:
                    for block in reply.iter_content(1 << 20):
                        cancel.raise_if_cancelled()
                        have += len(block)
                        if have > file.size:
                            raise SetupError("the file is larger than expected; nothing was installed")
                        out.write(block)
                        progress(have, file.size)
    except (requests.RequestException, OSError) as exc:
        raise SetupError(f"the download stopped: {exc}. Start it again to continue.") from exc
    if have != file.size:
        raise SetupError("the download ended early. Start it again to continue.")
    part.replace(final)
    return final


def install_stock(runtime: IntelligenceRuntime, tag: str, progress: Callable[[int, int], None],
                  cancel: Optional[CancelToken] = None) -> str:
    """Download one of the offered models. Returns its name for the quick check."""
    model, cancel = OFFERED.get(tag), cancel or CancelToken()
    if model is None:
        raise SetupError(f"{tag} is not one of the models JARVIS offers")
    known = _installed_as(model, runtime.model_details())
    if known:
        return known
    kind = find_runtime(runtime)["kind"]
    if kind is None:
        raise SetupError(f"nothing on this device can run models. Install Ollama from {GET_OLLAMA}")
    file = model.gguf if kind == "gguf" else None
    if kind == "gguf" and file is None:
        raise SetupError(f"{tag} is only available with Ollama")
    size = file.size if file else model.size
    copies = 2 if file else 1  # it is copied into the model store before the download is removed
    if detect().disk_free_gb * 1e9 < size * copies + 2e9:
        raise SetupError(f"it needs {size * copies / 1e9 + 2:.1f} GB of free disk space, and "
                         f"{detect().disk_free_gb:.1f} GB are free")
    if file is None:
        try:
            runtime.backends["ollama"].pull(tag, progress, cancel)
        except InferenceCancelled:
            raise
        except InferenceError as exc:
            raise SetupError(str(exc)) from exc
        name = f"ollama:{tag}"
        if name not in runtime.model_details():
            raise SetupError("Ollama reported success, but does not list the model")
        return name
    folder = runtime.data_dir / "downloads" / tag.replace(":", "-")
    path = _download(file, folder, progress, cancel)
    try:
        write_package(path, path.stem.rsplit("-Q4", 1)[0].lower(), kind="stock", base=file.repo, sha256=file.sha256)
        entry = runtime.store.install(folder, stock=True)
    except ModelStoreError as exc:
        path.unlink(missing_ok=True)  # it is not the file it should be; continuing it later would not help
        raise SetupError(f"{exc}. The download was removed.") from exc
    path.unlink()
    runtime.refresh_routes()
    return f"gguf:{entry.ref}"


class SetupJobs:
    """One download or check at a time, in the background, with its progress for the app."""

    def __init__(self, runtime: Callable[[], IntelligenceRuntime], gate: PolicyGate):
        self._runtime, self.gate = runtime, gate
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._cancel = CancelToken()
        self.job: Optional[Dict[str, Any]] = None

    def start(self, model: str, *, download: bool, ask: Optional[Ask] = None) -> Dict[str, Any]:
        """`download`: `model` is an offered tag, fetched if needed. Otherwise "backend:name", installed already."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise SetupError("another download or check is still running")
            if download and model not in OFFERED:
                raise SetupError(f"{model} is not one of the models JARVIS offers")
            self._cancel = CancelToken()
            self.job = {"model": model, "state": "downloading" if download else "checking", "done": 0, "total": 0,
                        "started_at": time.time(), "error": None, "passed": None}
            self._thread = threading.Thread(target=self._work, args=(self.job, download, ask), daemon=True)
            self._thread.start()
            return dict(self.job)

    def cancel(self) -> bool:
        """Stops a download; what is there already is kept for the next try. A check ends by itself."""
        running = self._thread is not None and self._thread.is_alive() and (self.job or {}).get("state") == "downloading"
        if running:
            self._cancel.cancel()
        return running

    def wait(self, seconds: float) -> None:
        if self._thread is not None:
            self._thread.join(seconds)

    def _work(self, job: Dict[str, Any], download: bool, ask: Optional[Ask]) -> None:
        def record(outcome: str) -> None:
            self.gate.audit.record("model_setup", tool="download_model" if download else "check_model",
                                   requester="this device", outcome=outcome, detail={"model": job["model"]})
        try:
            runtime = self._runtime()
            name = install_stock(runtime, job["model"], lambda done, total: job.update(done=done, total=total),
                                 self._cancel) if download else job["model"]
            job.update(state="checking", done=0, total=0)
            result = quick_bench(runtime, name, self.gate, ask=ask,
                                 progress=lambda step: job.update(done=step["done"], total=step["total"]))
            job.update(state="done", passed=result["passed"])
            record("installed and checked" if download else "checked")
        except InferenceCancelled:
            job.update(state="cancelled")
            record("cancelled")
        except (SetupError, CannotCheck) as exc:
            installed = download and job["state"] == "checking"
            job.update(state="failed", error=f"The model is installed but not checked, because {exc}." if installed else str(exc))
            record(f"failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - shown to the owner instead of a job that never ends
            logger.exception("Setting up %s failed", job["model"])
            job.update(state="failed", error=f"unexpected problem: {exc}")
            record("failed")


def setup_command(runtime: IntelligenceRuntime, gate: PolicyGate, *, yes: bool = False, ask: Optional[Ask] = None,
                  answer: Callable[[str], str] = input) -> int:
    """`jarvis-node setup`: look, offer, download, check."""
    seen = overview(runtime)
    print(f"This device is of the class '{seen['profile']}' ({seen['about']}).")
    if not seen["runtime"]["kind"]:
        print(f"Nothing here can run models yet. {seen['runtime']['help']}")
        return 1
    print(f"Models run with {seen['runtime']['name']}.")
    todo: List[Dict[str, Any]] = [o for o in seen["offers"] if not o["checked"]]
    if seen["try_smaller"]:
        print(f"The usual models of this class do not manage everything here ({seen['shortfall']}). A smaller one may.")
        todo = [{**o, "about": SPECS[classify(detect())].about, "installed": None} for o in seen["try_smaller"]]
    if not todo:
        print("Everything for this device is installed and checked.")
        return 0
    failed = 0
    for offer in todo[:1] if not seen["ready"] else todo:  # one model is enough to begin with
        size = f"{offer['size_bytes'] / 1e9:.1f} GB"
        question = f"Check {offer['model']}, which is installed (up to 5 minutes)?" if offer["installed"] else \
            f"Download {offer['model']} ({size}; {offer['about']}) and check it (up to 5 minutes)?"
        if not yes and answer(f"{question} [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing was changed.")
            continue
        failed += not _set_up(runtime, gate, offer["model"], ask)
    return 1 if failed else 0


def _set_up(runtime: IntelligenceRuntime, gate: PolicyGate, tag: str, ask: Optional[Ask]) -> bool:
    from agent.jarvis_agent.bench import report

    jobs, last = SetupJobs(lambda: runtime, gate), ""
    job = jobs.start(tag, download=True, ask=ask)
    try:
        while job["state"] in ("downloading", "checking"):
            jobs.wait(1.0)
            job = dict(jobs.job or {})
            line = f"  {job['state']}: " + (f"{job['done'] / 1e9:.2f} of {job['total'] / 1e9:.2f} GB"
                                           if job["state"] == "downloading" else f"{job['done']} of {job['total']} tasks")
            if job["total"] and line != last:
                print(line, end="\r", flush=True)
                last = line
    except KeyboardInterrupt:
        jobs.cancel()
        jobs.wait(30)
        print("\nStopped. Run it again to continue the download.")
        return False
    print()
    if job["state"] != "done":
        print(f"{tag}: {job['error'] or job['state']}")
        return False
    name = _installed_as(OFFERED[tag], runtime.model_details()) or f"ollama:{tag}"
    print(report(name, runtime.verified_results()[name]))
    return True


__all__ = ["OFFERED", "SetupError", "SetupJobs", "check_possible", "install_stock", "overview", "setup_command", "Progress"]
