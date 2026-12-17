"""GGUF models through a managed llama.cpp `llama-server` subprocess.

For devices where the `llama-cpp-python` binding is not installed but a llama.cpp
build is (desktop, or Termux on Android). One server runs at a time, bound to
127.0.0.1 on a free port, with `--jinja` so the model's own chat template
handles tool calls. Switching models stops the old server first, so memory use
stays at one model. Requests go through `OpenAICompatBackend`.

Binary lookup: `$JARVIS_LLAMA_SERVER`, then `$JARVIS_LLAMACPP_DIR/build/bin/llama-server`,
then `llama-server` on PATH.
"""

from __future__ import annotations

import atexit
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Iterator, List, Optional

import requests

from intelligence.inference.base import CancelToken, ChatResult, InferenceBackend, InferenceError
from intelligence.inference.openai_compat import OpenAICompatBackend


def find_llama_server() -> Optional[str]:
    explicit = os.getenv("JARVIS_LLAMA_SERVER")
    if explicit and Path(explicit).is_file():
        return explicit
    llama_dir = os.getenv("JARVIS_LLAMACPP_DIR")
    if llama_dir:
        candidate = Path(llama_dir) / "build" / "bin" / "llama-server"
        if candidate.is_file():
            return str(candidate)
    return shutil.which("llama-server")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServerBackend(InferenceBackend):
    name = "gguf"

    def __init__(self, model_dir: Optional[Path] = None, n_ctx: int = 4096, threads: Optional[int] = None,
                 binary: Optional[str] = None, startup_timeout: float = 120.0, request_timeout: float = 300.0):
        self.model_dir = Path(model_dir) if model_dir else None
        self.n_ctx = n_ctx
        self.threads = threads
        self.binary = binary
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self._proc: Optional[subprocess.Popen] = None
        self._model: Optional[str] = None
        self._client: Optional[OpenAICompatBackend] = None
        self._lock = threading.Lock()
        atexit.register(self.stop)

    def _binary(self) -> Optional[str]:
        return self.binary or find_llama_server()

    def available(self) -> bool:
        return self._binary() is not None

    def list_models(self) -> List[str]:
        if not self.model_dir or not self.model_dir.is_dir():
            return []
        return sorted(str(p) for p in self.model_dir.rglob("*.gguf"))

    def _resolve(self, model: str) -> Path:
        path = Path(model)
        if not path.is_file() and self.model_dir:
            path = self.model_dir / model
        if not path.is_file():
            raise InferenceError(f"GGUF model not found: {model}")
        return path

    def _ensure(self, model: str) -> OpenAICompatBackend:
        with self._lock:
            if self._model == model and self._proc and self._proc.poll() is None and self._client:
                return self._client
            self._stop_locked()
            binary = self._binary()
            if binary is None:
                raise InferenceError("llama-server not found (set JARVIS_LLAMACPP_DIR or JARVIS_LLAMA_SERVER)")
            path = self._resolve(model)
            port = _free_port()
            cmd = [binary, "-m", str(path), "--host", "127.0.0.1", "--port", str(port), "-c", str(self.n_ctx),
                   "--jinja", "--no-webui"]
            if self.threads:
                cmd += ["-t", str(self.threads)]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                          start_new_session=True)
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    err = (self._proc.stderr.read() if self._proc.stderr else b"").decode(errors="replace")
                    self._proc = None
                    raise InferenceError(f"llama-server exited while loading {path.name}: {err[-600:]}")
                try:
                    if requests.get(f"{url}/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.3)
            else:
                self._stop_locked()
                raise InferenceError(f"llama-server did not become ready for {path.name}")
            self._model = model
            self._client = OpenAICompatBackend(url, timeout=self.request_timeout, name=self.name)
            return self._client

    def chat(self, messages, model, tools=None, options=None, cancel: Optional[CancelToken] = None) -> ChatResult:
        return self._ensure(model).chat(messages, model, tools=tools, options=options, cancel=cancel)

    def stream(self, messages, model, options=None, cancel=None) -> Iterator[str]:
        yield from self._ensure(model).stream(messages, model, options=options, cancel=cancel)

    def unload(self, model: str) -> None:
        with self._lock:
            if self._model == model:
                self._stop_locked()

    def _stop_locked(self) -> None:
        proc, self._proc, self._model, self._client = self._proc, None, None, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    @property
    def resident_pid(self) -> Optional[int]:
        return self._proc.pid if self._proc and self._proc.poll() is None else None
