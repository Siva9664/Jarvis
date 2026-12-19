"""Model packages: verified install, health-checked upgrade with rollback, task routing, llama-server backend."""

import json
import os
import stat
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from intelligence.hardware import HardwareProfile
from intelligence.inference.base import ChatResult, InferenceError
from intelligence.inference.llamaserver import LlamaServerBackend
from intelligence.models import ModelStoreError
from intelligence.runtime import IntelligenceRuntime
from model_lab.export import llama_status, write_manifest
from tests.test_intelligence import FakeBackend


@pytest.fixture
def tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture(autouse=True)
def no_pin(monkeypatch):
    monkeypatch.delenv("JARVIS_MODEL", raising=False)


def hw(ram_free=8000):
    return HardwareProfile(os="linux", arch="x86_64", is_android=False, cpu_cores=8, cpu_model="cpu",
                           ram_total_mb=16000, ram_available_mb=ram_free, disk_free_gb=100, accelerators=[])


def make_package(root: Path, name="jarvis-tiny", sizes=None) -> Path:
    pkg = root / "pkg" / name
    pkg.mkdir(parents=True)
    for quant, size in (sizes or {"Q4_K_M": 4000, "Q8_0": 8000}).items():
        (pkg / f"{name}-{quant}.gguf").write_bytes(os.urandom(size))
    write_manifest(pkg, name, {"kind": "fine_tuned", "base_model": "Qwen/Qwen3-0.6B",
                               "metrics": {}})
    return pkg


def make_runtime(tmp, gguf_script=None, ram_free=8000):
    ollama = FakeBackend(name="ollama", models=["qwen3:4b"])
    gguf = FakeBackend(name="gguf", models=[], script=gguf_script)
    rt = IntelligenceRuntime(tmp / "rt", hardware=hw(ram_free), backends={"ollama": ollama, "gguf": gguf})
    rt.switch_model("qwen3:4b")
    return rt, ollama, gguf


def head(rt, task="chat"):
    return rt.router.routes[task][0].model


# --- install -----------------------------------------------------------------------------------

def test_install_verifies_checksum_and_never_changes_the_running_model(tmp):
    rt, _, _ = make_runtime(tmp)
    entry = rt.install(make_package(tmp), quant="Q4_K_M")
    assert entry.status == "candidate" and entry.backend == "gguf" and Path(entry.ref).is_file()
    assert entry.metrics["sha256"] and entry.metrics["quant"] == "Q4_K_M"
    assert rt.store.verify(entry.name)
    assert head(rt) == "qwen3:4b"  # installing is not switching


def test_tampered_package_is_refused_and_leaves_nothing_behind(tmp):
    rt, _, _ = make_runtime(tmp)
    pkg = make_package(tmp)
    (pkg / "jarvis-tiny-Q4_K_M.gguf").write_bytes(os.urandom(4000))  # same size, different bytes
    with pytest.raises(ModelStoreError, match="checksum"):
        rt.install(pkg, quant="Q4_K_M")
    assert rt.registry.get("jarvis-tiny-q4_k_m") is None
    assert [p.name for p in rt.store.root.iterdir()] == []


def test_quantization_is_chosen_to_fit_the_memory_budget(tmp):
    pkg = make_package(tmp, sizes={"Q4_K_M": 3000, "Q8_0": 9000})
    rt, _, _ = make_runtime(tmp)
    rt.store.install(pkg, max_bytes=5000)
    assert rt.store.installed()[0].quant == "Q4_K_M"
    with pytest.raises(ModelStoreError, match="memory budget"):
        rt.store.install(pkg, max_bytes=1000)


def test_non_package_directory_is_rejected(tmp):
    rt, _, _ = make_runtime(tmp)
    (tmp / "junk").mkdir()
    (tmp / "junk" / "manifest.json").write_text(json.dumps({"name": "x"}))
    with pytest.raises(ModelStoreError):
        rt.install(tmp / "junk")


# --- upgrade / rollback -------------------------------------------------------------------------

def test_healthy_upgrade_becomes_active(tmp):
    rt, _, gguf = make_runtime(tmp, gguf_script=[ChatResult("ready")])
    entry = rt.install(make_package(tmp), quant="Q4_K_M")
    out = rt.upgrade(entry.name, force=True)
    assert out["status"] == "upgraded" and out["previous"] == "qwen3:4b"
    assert head(rt) == entry.ref and gguf.calls


def test_failed_upgrade_rolls_back_and_assistant_keeps_answering(tmp):
    rt, ollama, _ = make_runtime(tmp, gguf_script=[InferenceError("model file is corrupt")])
    entry = rt.install(make_package(tmp), quant="Q4_K_M")
    out = rt.upgrade(entry.name, force=True)
    assert out["status"] == "rolled_back" and out["active"] == "qwen3:4b"
    assert rt.registry.get(entry.name).status == "rejected"
    assert head(rt) == "qwen3:4b"
    assert rt.engine().respond("s1", "hello").ok and ollama.calls[-1]["model"] == "qwen3:4b"


def test_failed_first_model_is_demoted_and_cannot_be_resurrected_by_rollback(tmp):
    gguf = FakeBackend(name="gguf", models=[], script=[ChatResult("")])  # empty reply fails the check
    rt = IntelligenceRuntime(tmp / "rt", hardware=hw(), backends={"gguf": gguf,
                                                                  "ollama": FakeBackend("ollama", ["qwen3:4b"])})
    entry = rt.install(make_package(tmp), quant="Q4_K_M")
    out = rt.upgrade(entry.name, force=True)
    assert out["status"] == "rolled_back" and out["active"] is None
    assert rt.registry.get(entry.name).status == "rejected"
    with pytest.raises(Exception, match="nothing to roll back"):
        rt.rollback()


def test_unmeasured_candidate_cannot_be_promoted_without_force(tmp):
    rt, _, _ = make_runtime(tmp)
    entry = rt.install(make_package(tmp), quant="Q4_K_M")
    with pytest.raises(Exception, match="benchmark it first"):
        rt.upgrade(entry.name)
    assert head(rt) == "qwen3:4b"


def test_active_model_cannot_be_uninstalled(tmp):
    rt, _, _ = make_runtime(tmp, gguf_script=[ChatResult("ready")])
    entry = rt.install(make_package(tmp), quant="Q4_K_M")
    rt.upgrade(entry.name, force=True)
    with pytest.raises(ModelStoreError, match="active"):
        rt.store.uninstall(entry.name)


# --- task-aware routing ---------------------------------------------------------------------------

def test_better_measured_tool_model_leads_only_the_tools_route(tmp):
    rt, _, _ = make_runtime(tmp)
    rt.registry.register("qwen3:4b", "ollama", "qwen3:4b",
                         metrics={"benchmark": "jarvis-v2-test", "pass_rate": 0.6, "checks": {"tool_name": 0.5,
                                                                                               "math_correct": 0.9}})
    rt.registry.register("jarvis-tools", "ollama", "jarvis-tools",
                         metrics={"benchmark": "jarvis-v2-test", "pass_rate": 0.55, "checks": {"tool_name": 0.9,
                                                                                                "math_correct": 0.4}})
    rt.registry.register("other-bench", "ollama", "other-bench",
                         metrics={"benchmark": "different", "checks": {"math_correct": 1.0}})
    rt.refresh_routes()
    assert head(rt, "tools") == "jarvis-tools"
    assert head(rt, "chat") == "qwen3:4b" and head(rt, "reasoning") == "qwen3:4b"


def test_resources_report_live_ram_and_power(tmp):
    rt, _, _ = make_runtime(tmp)
    res = rt.resources()
    assert res["ram_total_mb"] > 0 and "on_ac_power" in res and "memory_budget_mb" in res


# --- llama-server backend (real subprocess, stand-in server) -----------------------------------------

FAKE_SERVER = textwrap.dedent('''\
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1]); model = args[args.index("-m") + 1]
    assert "--jinja" in args and args[args.index("--host") + 1] == "127.0.0.1"
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, obj):
            body = json.dumps(obj).encode(); self.send_response(200)
            self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            self._send({"status": "ok"})
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = f"pid {os.getpid()} model {os.path.basename(model)}: " + req["messages"][-1]["content"]
            self._send({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 5}})
    HTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def test_llama_server_backend_starts_switches_and_stops_real_processes(tmp):
    script = tmp / "llama-server"
    script.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    models = tmp / "models"
    models.mkdir()
    for n in ("a.gguf", "b.gguf"):
        (models / n).write_bytes(b"GGUF")
    be = LlamaServerBackend(models, binary=str(script), startup_timeout=20)
    try:
        assert be.available() and len(be.list_models()) == 2
        r1 = be.chat([{"role": "user", "content": "hi"}], "a.gguf")
        pid_a = be.resident_pid
        assert "model a.gguf: hi" in r1.content and r1.completion_tokens == 5
        r2 = be.chat([{"role": "user", "content": "again"}], "a.gguf")
        assert be.resident_pid == pid_a and "again" in r2.content  # same model reuses the server
        be.chat([{"role": "user", "content": "x"}], "b.gguf")
        assert be.resident_pid != pid_a  # one model resident at a time
        with pytest.raises(ProcessLookupError):
            os.kill(pid_a, 0)
        with pytest.raises(InferenceError, match="not found"):
            be.chat([{"role": "user", "content": "x"}], "missing.gguf")
    finally:
        be.stop()
    assert be.resident_pid is None


def test_chatty_server_does_not_block_on_its_log_and_thinking_is_off(tmp):
    """The server logs to stderr; an unread pipe would fill after 64 KB and freeze a long benchmark."""
    script = tmp / "llama-server"
    noisy = FAKE_SERVER.replace("            text = f", "            sys.stderr.write('x' * 100_000); sys.stderr.flush()\n"
                                "            assert req['chat_template_kwargs'] == {'enable_thinking': False}\n"
                                "            text = f")
    script.write_text(f"#!{sys.executable}\n" + noisy)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    (tmp / "a.gguf").write_bytes(b"GGUF")
    be = LlamaServerBackend(tmp, binary=str(script), startup_timeout=20, request_timeout=10)
    try:
        for _ in range(3):
            assert "hi" in be.chat([{"role": "user", "content": "hi"}], "a.gguf").content
    finally:
        be.stop()


def test_llama_server_backend_unavailable_without_binary(tmp, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp))
    monkeypatch.setenv("HOME", str(tmp))  # no toolchain build under the home directory either
    monkeypatch.delenv("JARVIS_LLAMACPP_DIR", raising=False)
    monkeypatch.delenv("JARVIS_LLAMA_SERVER", raising=False)
    assert not LlamaServerBackend(tmp).available()


def test_llama_status_reports_checkout_state(monkeypatch, tmp):
    monkeypatch.setenv("JARVIS_LLAMACPP_DIR", str(tmp))
    assert llama_status()["available"] is False


def test_real_quantized_model_installs_upgrades_and_answers(tmp):
    """Real GGUF through a real llama-server (skips unless the toolchain and a package exist)."""
    from model_lab import lab_dir
    from model_lab.export import llama_dir

    d = llama_dir()
    pkg = lab_dir() / "packages" / "smollm2-135m-base"
    server = d / "build" / "bin" / "llama-server" if d else None
    if not (server and server.is_file() and (pkg / "manifest.json").is_file()):
        pytest.skip("llama.cpp build or smollm2-135m-base package not present")
    gguf = LlamaServerBackend(tmp / "rt" / "models", binary=str(server), threads=2)
    rt = IntelligenceRuntime(tmp / "rt", hardware=hw(), backends={"gguf": gguf,
                                                                  "ollama": FakeBackend("ollama", [], up=False)})
    try:
        entry = rt.install(pkg, quant="Q4_K_M")
        assert rt.store.verify(entry.name)
        assert rt.upgrade(entry.name, force=True)["status"] == "upgraded"
        result = rt.engine().respond("s1", "What is the capital of France? One word.")
        assert result.ok and "paris" in result.content.lower()
    finally:
        gguf.stop()
