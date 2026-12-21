"""First-run setup: what is offered, a real download over HTTP with its checksum, and the check right after it."""

import hashlib
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from agent.jarvis_agent import bench, model_setup
from agent.jarvis_agent.model_setup import SetupError, SetupJobs, install_stock, overview, setup_command
from agent.jarvis_agent.node import JarvisNode, build_control_app
from intelligence.inference.base import CancelToken, InferenceCancelled
from intelligence.inference.llamaserver import gguf_details
from intelligence.profiles import QWEN_06B, SPECS, GgufFile, Profile
from intelligence.runtime import IntelligenceRuntime
from intelligence.verified import KINDS
from security.audit import AuditLog
from security.gate import PolicyGate
from tests.test_intelligence import FakeBackend
from tests.test_runtime import hw, mark_checked

FIRST = SPECS[Profile.STANDARD].models[0]
WEIGHTS = b"GGUF" + bytes(range(256)) * 9000


@pytest.fixture(autouse=True)
def device(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_LAB_DIR", str(tmp_path / "lab"))
    monkeypatch.delenv("JARVIS_MODEL", raising=False)
    monkeypatch.setattr(model_setup, "detect", hw)
    monkeypatch.setattr(bench, "detect", hw)


class Ollama(FakeBackend):
    def __init__(self, models=(), up=True):
        super().__init__("ollama", models, up=up)
        self.pulled = []

    def version(self):
        return "0.40.22"

    def pull(self, model, progress, cancel=None):
        for done in (1, 2):
            cancel.raise_if_cancelled()
            progress(done * 10**9, 2 * 10**9)
        self.pulled.append(model)
        self.models.append(model)


class Own(FakeBackend):
    """JARVIS's own runtime, without Ollama."""

    def __init__(self, root):
        super().__init__("gguf", [])
        self.root = root

    def list_models(self):
        return sorted(map(str, self.root.rglob("*.gguf")))

    def details(self):
        return gguf_details(self.list_models())


def runtime(tmp_path, ollama=None, **kw):
    return IntelligenceRuntime(tmp_path / "ai", hardware=hw(), verified_only=True, backends={
        "ollama": ollama or Ollama(), "gguf": FakeBackend("gguf", [], up=False), **kw})


def checked_by(monkeypatch, passed=KINDS):
    def quick(rt, model, gate, **kw):
        kw["progress"]({"done": 30, "total": 30})
        mark_checked(rt, model, work=passed, tokens_per_second=9.0)
        return {"passed": list(passed)}
    monkeypatch.setattr(model_setup, "quick_bench", quick)


def gate(tmp_path):
    return PolicyGate(audit=AuditLog(tmp_path / "audit.db"))


def test_the_model_for_this_device_is_offered_with_its_size(tmp_path):
    seen = overview(runtime(tmp_path))
    assert seen["runtime"] == {"kind": "ollama", "name": "Ollama 0.40.22"} and seen["profile"] == "standard"
    assert [(o["model"], o["size_bytes"], o["installed"]) for o in seen["offers"]] == [
        (m.tag, m.size, None) for m in SPECS[Profile.STANDARD].models]
    assert not seen["ready"] and seen["try_smaller"] == []
    nothing = overview(runtime(tmp_path / "2", Ollama(up=False)))
    assert nothing["runtime"]["kind"] is None and "ollama.com/download" in nothing["runtime"]["help"]


def test_download_is_followed_by_the_check(tmp_path, monkeypatch):
    checked_by(monkeypatch)
    rt = runtime(tmp_path)
    jobs = SetupJobs(lambda: rt, gate(tmp_path))
    jobs.start(FIRST.tag, download=True)
    jobs.wait(10)
    assert jobs.job["state"] == "done" and jobs.job["passed"] == list(KINDS), jobs.job
    assert rt.backends["ollama"].pulled == [FIRST.tag]
    assert overview(rt)["offers"][0]["checked"] and overview(rt)["ready"]
    assert jobs.gate.audit.entries(1)[0]["outcome"] == "installed and checked"
    with pytest.raises(SetupError, match="not one of the models"):
        jobs.start("somebody/else:latest", download=True)


def test_a_failed_check_after_the_download_says_what_is_there(tmp_path, monkeypatch):
    def refuse(*a, **kw):
        raise bench.CannotCheck("the battery is at 15%")
    monkeypatch.setattr(model_setup, "quick_bench", refuse)
    jobs = SetupJobs(lambda: runtime(tmp_path), gate(tmp_path))
    jobs.start(FIRST.tag, download=True)
    jobs.wait(10)
    assert jobs.job["state"] == "failed"
    assert jobs.job["error"] == "The model is installed but not checked, because the battery is at 15%."


def test_a_class_whose_models_fail_here_leads_to_a_smaller_one(tmp_path):
    rt = runtime(tmp_path, Ollama([m.tag for m in SPECS[Profile.STANDARD].models]))
    mark_checked(rt, work=["classify"], tokens_per_second=1.0)
    assert [m["model"] for m in overview(rt)["try_smaller"]] == ["qwen3:1.7b"]


def test_nothing_is_downloaded_without_a_yes_or_without_space(tmp_path, monkeypatch, capsys):
    asked = []
    rt = runtime(tmp_path)
    assert setup_command(rt, gate(tmp_path), answer=lambda q: asked.append(q) or "") == 0
    assert "2.5 GB" in asked[0] and rt.backends["ollama"].pulled == []

    def full():
        return replace(hw(), disk_free_gb=3.0)
    monkeypatch.setattr(model_setup, "detect", full)
    with pytest.raises(SetupError, match="4.5 GB of free disk space, and 3.0 GB are free"):
        install_stock(rt, FIRST.tag, lambda *a: None)


# --- without Ollama: one exact file --------------------------------------------------------------------------------

@pytest.fixture
def server(monkeypatch):
    """Serves the weights in ranges, like the real one. `cut`: end the first answer after so many bytes."""
    seen = {"ranges": [], "cut": None, "data": WEIGHTS}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            wanted = self.headers.get("Range")
            seen["ranges"].append(wanted)
            start = int(wanted[6:-1]) if wanted else 0
            body = seen["data"][start:]
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            cut, seen["cut"] = seen["cut"], None
            self.wfile.write(body[:cut])

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(GgufFile, "url", property(lambda self: f"http://127.0.0.1:{httpd.server_port}/{self.file}"))
    known = GgufFile("test/Tiny", "r1", "Qwen3-0.6B-Q4_K_M.gguf", len(WEIGHTS), hashlib.sha256(WEIGHTS).hexdigest())
    model = replace(QWEN_06B, gguf=known)
    monkeypatch.setitem(model_setup.OFFERED, model.tag, model)
    yield seen
    httpd.shutdown()


def own_runtime(tmp_path):
    return runtime(tmp_path, Ollama(up=False), gguf=Own(tmp_path / "ai" / "models"))


def test_a_cut_off_download_continues_and_the_file_is_verified(tmp_path, server):
    rt, seen = own_runtime(tmp_path), []
    server["cut"] = 1_100_000
    with pytest.raises(SetupError, match="Start it again to continue"):
        install_stock(rt, QWEN_06B.tag, lambda *a: None)
    name = install_stock(rt, QWEN_06B.tag, lambda done, total: seen.append((done, total)))
    have = int(server["ranges"][1][6:-1])
    assert 0 < have <= 1_100_000 and server["ranges"][0] is None and seen[-1] == (len(WEIGHTS), len(WEIGHTS))
    assert name.startswith("gguf:") and open(name[5:], "rb").read() == WEIGHTS
    mark_checked(rt, name, work=["chat"])
    assert [str(t) for t in rt.router.routes["chat"]] == [name]  # a stock model needs no further approval
    assert install_stock(rt, QWEN_06B.tag, lambda *a: pytest.fail("downloaded again")) == name
    assert not list((tmp_path / "ai" / "downloads").rglob("*.gguf*"))


def test_a_file_that_is_not_the_expected_one_is_refused(tmp_path, server):
    server["data"] = WEIGHTS[:-1] + b"!"
    rt = own_runtime(tmp_path)
    with pytest.raises(SetupError, match="checksum mismatch"):
        install_stock(rt, QWEN_06B.tag, lambda *a: None)
    assert rt.model_details() == {} and not list((tmp_path / "ai" / "downloads").rglob("*.gguf*"))


def test_a_stopped_download_keeps_its_part(tmp_path, server):
    cancel = CancelToken()
    with pytest.raises(InferenceCancelled):
        install_stock(own_runtime(tmp_path), QWEN_06B.tag, lambda done, total: cancel.cancel(), cancel)
    assert list((tmp_path / "ai" / "downloads").rglob("*.part"))


def test_the_app_starts_a_download_and_follows_it(tmp_path, monkeypatch):
    checked_by(monkeypatch)
    node = JarvisNode(tmp_path / "node", discovery=False, hub=False, runtime=runtime(tmp_path))
    api = TestClient(build_control_app(node), headers={"Authorization": f"Bearer {node.control_token}"})
    assert api.get("/models/setup").json()["job"] is None
    assert api.post("/models/setup", json={"model": "evil/model"}).status_code == 409
    assert api.post("/models/setup", json={"model": FIRST.tag}).json()["model"] == FIRST.tag
    node.model_jobs.wait(10)
    seen = api.get("/models/setup").json()
    assert seen["job"]["state"] == "done" and seen["offers"][0]["passed"] == list(KINDS)
    assert api.post("/models/setup/cancel").json() == {"cancelled": False}
