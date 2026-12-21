"""Unified intelligence runtime: hardware-aware selection, switching, rollback, offline engine."""

import os
import tempfile
from pathlib import Path

import pytest

from intelligence.hardware import Accelerator, HardwareProfile
from intelligence.inference.base import ChatResult, InferenceError
from intelligence.inference.llamacpp_inprocess import LlamaCppInProcessBackend
from intelligence.registry import ModelRegistry, RegistryError
from intelligence.runtime import IntelligenceRuntime
from intelligence.verified import KINDS
from tests.test_intelligence import FakeBackend


def hw(ram_free=8000, ram_total=16000, gpu_mb=0, android=False):
    acc = [Accelerator("cuda", "gpu", gpu_mb, True)] if gpu_mb else []
    return HardwareProfile(os="linux", arch="x86_64", is_android=android, cpu_cores=8, cpu_model="cpu",
                           ram_total_mb=ram_total, ram_available_mb=ram_free, disk_free_gb=100, accelerators=acc)


@pytest.fixture
def tmp():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture(autouse=True)
def no_pin(monkeypatch):
    monkeypatch.delenv("JARVIS_MODEL", raising=False)


def runtime(tmp, hardware, installed, **kw):
    ollama = FakeBackend(name="ollama", models=installed, **kw)
    rt = IntelligenceRuntime(tmp, hardware=hardware, backends={"ollama": ollama})
    return rt, ollama


def mark_checked(rt, *models, work=KINDS, **measured):
    """As if these models had passed the quick bench on this device."""
    details = rt.model_details()
    for model in models or details:
        rt.verified.save(model, details[model].get("fingerprint"), {"passed": list(work), **measured})
    rt.refresh_routes()
    return rt


def chat_route(rt):
    return [t.model for t in rt.router.routes["chat"]]


def test_laptop_gets_best_installed_model_and_only_smaller_fallbacks(tmp):
    rt, _ = runtime(tmp, hw(), ["qwen3:14b", "qwen3:4b", "qwen3:0.6b", "qwen3.5:2b"])
    route = chat_route(rt)
    assert route[0] == "qwen3:4b"  # 14b does not fit an EDGE budget
    assert "qwen3:14b" not in route
    assert route[1:] == ["qwen3.5:2b", "qwen3:0.6b"]


def test_gpu_machine_and_phone_choose_differently(tmp):
    installed = ["qwen3:14b", "qwen3:8b", "qwen3:4b", "qwen3.5:0.8b"]
    gpu, _ = runtime(tmp / "gpu", hw(gpu_mb=16000), installed)
    phone, _ = runtime(tmp / "phone", hw(ram_free=2500, ram_total=6000, android=True), installed)
    assert chat_route(gpu)[0] == "qwen3:14b"
    assert chat_route(phone)[0] == "qwen3.5:0.8b"


def test_low_memory_now_steps_down(tmp):
    rt, _ = runtime(tmp, hw(ram_free=3000), ["qwen3:4b", "qwen3.5:2b"])
    assert chat_route(rt)[0] == "qwen3.5:2b"  # 0.7 x 3000 MB cannot hold the 4B model right now


def test_a_restart_keeps_the_model_that_is_still_loaded(tmp):
    """Low free memory is then the sign that the model is there, not that it does not fit."""
    ollama = FakeBackend(name="ollama", models=["qwen3:4b", "qwen3.5:2b"])
    ollama.loaded_models = lambda: ["qwen3:4b"]
    rt = IntelligenceRuntime(tmp, hardware=hw(ram_free=3000), backends={"ollama": ollama, "gguf": FakeBackend()})
    assert chat_route(rt)[0] == "qwen3:4b"
    assert rt.loaded_models() == {"ollama": ["qwen3:4b"]}  # a backend that cannot tell is left out


@pytest.mark.parametrize("answer, expected", [
    ({"models": [{"name": "qwen3:4b", "size": 5113412320}]}, ["qwen3:4b"]), ({"models": []}, []),
    ({"models": None}, []), ([], None), (None, None)])
def test_ollama_says_which_models_are_loaded(monkeypatch, answer, expected):
    import requests

    from intelligence.inference.ollama import OllamaBackend

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return answer

    def get(url, timeout):
        assert url.endswith("/api/ps")
        if answer is None:
            raise requests.ConnectionError("not running")
        return Reply()

    monkeypatch.setattr(requests, "get", get)
    assert OllamaBackend("http://ollama.invalid").loaded_models() == expected


def test_switch_and_rollback_change_the_live_route(tmp):
    rt, ollama = runtime(tmp, hw(), ["qwen3:4b", "jarvis-tuned"])
    rt.switch_model("qwen3:4b")
    rt.switch_model("jarvis-tuned")
    assert chat_route(rt)[0] == "jarvis-tuned"
    rt.engine().respond("s1", "hello")
    assert ollama.calls[-1]["model"] == "jarvis-tuned"
    rt.rollback()
    assert chat_route(rt)[0] == "qwen3:4b"
    assert rt.registry.get("jarvis-tuned").status == "rejected"


def test_failed_upgrade_falls_back_then_rolls_back(tmp):
    rt, ollama = runtime(tmp, hw(), ["qwen3:4b", "broken-upgrade"],
                         script=[InferenceError("model crashed"), ChatResult("fallback answer")])
    rt.switch_model("qwen3:4b")
    rt.switch_model("broken-upgrade")
    result = rt.engine().respond("s1", "hi")
    assert result.ok and result.content == "fallback answer"  # router fell back within the request
    assert [c["model"] for c in ollama.calls] == ["broken-upgrade", "qwen3:4b"]
    rt.rollback()
    assert chat_route(rt)[0] == "qwen3:4b"


def test_rollback_without_history_is_refused(tmp):
    rt, _ = runtime(tmp, hw(), ["qwen3:4b"])
    with pytest.raises(RegistryError):
        rt.rollback()


def test_engine_answers_with_memory_and_no_network(tmp, monkeypatch):
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(var, raising=False)
    rt, ollama = runtime(tmp, hw(), ["qwen3:4b"], script=[ChatResult("Kavya's birthday is March 3.")])
    rt.memory.add("Kavya's birthday is March 3", kind="semantic", source="user")
    result = rt.engine().respond("s1", "When is Kavya's birthday?")
    assert result.ok
    system = ollama.calls[0]["messages"][0]["content"]
    assert "March 3" in system  # retrieved from local memory into the prompt


def test_registry_model_on_another_backend_leads(tmp):
    reg = ModelRegistry(tmp / "models.db")
    reg.register("jarvis-gguf", "gguf", "/models/jarvis.gguf", metrics={"pass_rate": 0.9})
    reg.promote("jarvis-gguf")
    ollama = FakeBackend(name="ollama", models=["qwen3:4b"])
    rt = IntelligenceRuntime(tmp, hardware=hw(), registry=reg,
                             backends={"ollama": ollama, "gguf": LlamaCppInProcessBackend(tmp / "none")})
    assert [str(t) for t in rt.router.routes["chat"]][0] == "gguf:/models/jarvis.gguf"


def test_gguf_backend_reports_unavailable_without_package(tmp):
    b = LlamaCppInProcessBackend(tmp)
    if b.available():
        pytest.skip("llama-cpp-python installed")
    with pytest.raises(InferenceError):
        b.chat([{"role": "user", "content": "hi"}], "missing.gguf")


@pytest.mark.skipif(os.getenv("JARVIS_LIVE_OLLAMA") != "1", reason="set JARVIS_LIVE_OLLAMA=1 to run against Ollama")
def test_live_local_model_through_runtime(tmp):
    rt = IntelligenceRuntime(tmp)
    result = rt.engine().respond("live", "What is 12 + 30? Reply with just the number.")
    assert result.ok and "42" in result.content


def test_thinking_only_models_get_think_true_so_answers_stay_clean(monkeypatch):
    from intelligence.inference import ollama as mod

    templates = {
        "thinker": {"capabilities": ["completion", "tools", "thinking"], "template": "{{ if $.IsThinkSet }}<think>"},
        "hybrid": {"capabilities": ["completion", "thinking"],
                   "template": "{{ if and $.IsThinkSet (not $.Think) -}} /no_think {{ end }}"},
        "plain": {"capabilities": ["completion"], "template": ""},
        "from-file": {"capabilities": ["completion", "thinking"], "template": "{%- if '</think>' in content %}",
                      "model_info": {"general.finetune": "Instruct"}},
    }

    class Resp:
        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    monkeypatch.setattr(mod.requests, "post", lambda url, json, timeout: Resp(templates[json["model"]]))
    b = mod.OllamaBackend("http://x")
    assert b._payload([], "thinker", None, None, True)["think"] is True
    assert b._payload([], "hybrid", None, None, True)["think"] is False
    assert b._payload([], "plain", None, None, True)["think"] is False
    assert b._payload([], "from-file", None, None, True)["think"] is False and not b.thinking_only("from-file")

    def asked(model, think):
        return b._payload([{"role": "user", "content": "x"}], model, None, {"think": think, "num_ctx": 9}, True)

    off = asked("thinker", False)  # "think": false would put the thoughts into the answer
    assert off["think"] is True and off["messages"][-1] == mod.NO_THOUGHT and off["options"] == {"num_ctx": 9}
    assert asked("thinker", True)["think"] is True and len(asked("thinker", True)["messages"]) == 1
    assert asked("hybrid", True)["think"] is True and asked("hybrid", False)["think"] is False
    assert "think" not in asked("plain", True) and asked("plain", False)["think"] is False


def test_answer_length_depends_on_whether_the_model_thinks(monkeypatch):
    import intelligence.inference.ollama as mod

    b = mod.OllamaBackend("http://x")
    monkeypatch.setattr(b, "_thinking", lambda model: {"can": model != "plain", "only": model == "thinker"})

    def asked(model, **options):
        return b._payload([{"role": "user", "content": "x"}], model, None, {"num_predict": 4096, **options}, True)

    both = {"thinking_tokens": 8192, "quick_tokens": 512}
    quick = asked("thinker", **both)
    assert quick["options"] == {"num_predict": 512} and quick["messages"][-1]["content"] == mod.CODE_START
    assert asked("thinker", think=True, **both)["options"] == {"num_predict": 8192}
    assert asked("thinker", thinking_tokens=8192)["options"] == {"num_predict": 8192}
    assert asked("thinker", think=False, **both)["options"] == {"num_predict": 4096}
    for model in ("plain", "hybrid"):  # these answer at once anyway
        assert asked(model, **both)["options"] == {"num_predict": 4096} and len(asked(model, **both)["messages"]) == 1
    assert asked("hybrid", think=True, **both)["options"] == {"num_predict": 8192}

    monkeypatch.setattr(b, "_iter_chunks", lambda payload, cancel: iter([{"message": {"content": "x = 1\n```"}, "done": True}]))
    assert b.chat([{"role": "user", "content": "x"}], "thinker", options=both).content == "```python\nx = 1\n```"


def test_a_model_is_released_after_its_answer_only_when_asked():
    with tempfile.TemporaryDirectory() as tmp:
        rt, ollama = runtime(tmp, hw(), ["qwen3:4b"], script=[ChatResult("a"), ChatResult("b")])
        gone = []
        ollama.unload = gone.append
        assert rt.generate([{"role": "user", "content": "x"}], "ollama:qwen3:4b") == "a" and gone == []
        assert rt.generate([{"role": "user", "content": "x"}], "ollama:qwen3:4b", release=1) == "b"
        assert gone == ["qwen3:4b"] and "release" not in ollama.calls[-1].get("options", {})


def test_llama_server_gets_the_thinking_setting_of_a_request(monkeypatch):
    from intelligence.inference import openai_compat as mod

    sent = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(mod.requests, "post", lambda url, json, **kw: sent.append(json) or Resp())
    b = mod.OpenAICompatBackend("http://x", template_kwargs={"enable_thinking": False})
    for options in ({"think": True}, {"think": False}, {}):
        b.chat([], "m", options=options)
    assert [s["chat_template_kwargs"]["enable_thinking"] for s in sent] == [True, False, False]
    mod.OpenAICompatBackend("http://x").chat([], "m", options={"think": True})
    assert "chat_template_kwargs" not in sent[-1]  # another server may not know it


@pytest.mark.parametrize("thinking, content, reason", [
    ("long thoughts " * 50, "", "while thinking"), ("", "def add(a, b):\n" * 50, "file is too long")])
def test_a_cut_off_answer_says_what_used_the_space(tmp_path, monkeypatch, thinking, content, reason):
    runtime = IntelligenceRuntime(tmp_path, backends={})
    monkeypatch.setattr(runtime.router, "chat", lambda *a, **k: ChatResult(content, thinking=thinking,
                                                                           finish_reason="length"))
    with pytest.raises(InferenceError, match=reason):
        runtime.generate([{"role": "user", "content": "fix it"}])
