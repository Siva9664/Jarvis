"""Ctrl+C and terminate (what systemd sends) let the node finish its shutdown, so nothing it started keeps running."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

START = """
import asyncio, socket, subprocess, sys
from pathlib import Path
from agent.jarvis_agent import desktop, node as n

data, which = Path(sys.argv[1]), sys.argv[2]
child = subprocess.Popen(["sleep", "60"], start_new_session=True)
(data / "child").write_text(str(child.pid))
real_stop = n.JarvisNode.stop

async def stop(self):
    await real_stop(self)
    await asyncio.sleep(0.2)  # a cancelled shutdown would end here
    child.kill(); child.wait()
    (data / "stopped").write_text("yes")

n.JarvisNode.stop = stop
if which == "node":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    n.main(["run", "--data-dir", str(data), "--port", "0", "--control-port", str(port), "--no-discovery"])
else:
    desktop.assets = lambda: data / "site"
    desktop.main(["--data-dir", str(data), "--port", "0", "--control-port", "0", "--no-discovery", "--no-browser"])
"""


def answers(port_file: Path) -> bool:
    import httpx
    try:
        return httpx.get(f"http://127.0.0.1:{port_file.read_text().strip()}/status", timeout=2,
                         trust_env=False).status_code == 401
    except (OSError, ValueError, httpx.HTTPError):
        return False


@pytest.mark.skipif(os.name != "posix", reason="Windows cannot send SIGINT or SIGTERM to another process")
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("which", ["node", "desktop"])
def test_a_stop_signal_lets_the_node_finish_its_shutdown(tmp_path, which, sig):
    (tmp_path / "site" / "assets").mkdir(parents=True)
    (tmp_path / "site" / "index.html").write_text("<html><head></head></html>")
    env = {**os.environ, "JARVIS_OLLAMA_URL": "http://127.0.0.1:1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.Popen([sys.executable, "-c", START, str(tmp_path), which], cwd=ROOT, env=env)
    try:
        deadline = time.monotonic() + 30
        while not answers(tmp_path / "control.port"):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.1)
        proc.send_signal(sig)
        assert proc.wait(timeout=20) == 0
        assert (tmp_path / "stopped").exists()
        assert not (tmp_path / "control.port").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        child = tmp_path / "child"
        if child.exists() and not (tmp_path / "stopped").exists():
            os.kill(int(child.read_text()), signal.SIGKILL)
