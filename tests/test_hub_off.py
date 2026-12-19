"""With the hub switched off, two paired devices still do a whole task with the owner's approval."""

import asyncio
import socket

import httpx
import pytest
import uvicorn

from agent.jarvis_agent.core import config as agent_config
from agent.jarvis_agent.core.config import AgentConfig
from backend.app.core.config import get_config
from backend.app.core.identity import hub_identity
from backend.app.main import app
from tests.test_assistant import BROKEN, FIXED, ask, code, environment, node, pair, project  # noqa: F401
from tests.test_hub_approvals import until  # awaits its check and returns what it found
from tests.test_mesh import run
from tests.test_workspace import git

PIN = "2468"


def test_a_full_task_with_approval_works_with_the_hub_switched_off(tmp_path, monkeypatch):
    async def scenario():
        folder = project(tmp_path)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        phone = node(tmp_path, "phone", ["qwen3:0.6b"])
        gpu = node(tmp_path, "gpu-pc", ["qwen3:4b"], [code(FIXED)])
        try:
            for n in (phone, gpu):
                found = AgentConfig(device_id=n.identity.device_id, device_name=n.name, work_dir=tmp_path,
                                    cluster_secret=get_config().cluster_secret, brain_url=f"http://127.0.0.1:{port}",
                                    brain_ws_url=f"ws://127.0.0.1:{port}/ws/agent")
                monkeypatch.setattr(agent_config, "get_agent_config", lambda found=found: found)
                n.hub_enabled = True
                await n.start()
            gpu.add_project(str(folder))
            gpu.set_pin(PIN)
            await pair(phone, gpu)

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as owner:
                token = (await owner.post("/api/auth/client-token", json={
                    "cluster_secret": get_config().cluster_secret})).json()["token"]

                async def connected():
                    seen = [(await owner.get(f"/api/devices/{n.identity.device_id}", headers={
                        "Authorization": f"Bearer {token}"})).json().get("ws_connected") for n in (phone, gpu)]
                    return all(seen)
                await until(connected)  # both really used the hub before it went away

            server.should_exit = True
            await serving
            with pytest.raises(ConnectionRefusedError):
                socket.create_connection(("127.0.0.1", port), timeout=2)

            done, approvals = await ask(phone, "fix the failing tests in app-a")
            assert done.state == "done", done.reply
            assert "1 passed, exit code 0" in done.reply
            assert git(folder, "show", f"{done.branch}:calc.py") == FIXED
            assert (folder / "calc.py").read_text() == BROKEN
            assert "write_project_file" in [a["tool_name"] for a in approvals]

            # refusing still means no, and the riskiest level still needs the PIN, checked by the GPU PC itself
            victim = tmp_path / "old.txt"
            victim.write_text("x")
            for approve, typed, gone in ((False, "", False), (True, PIN, True)):
                deleting = asyncio.create_task(phone.mesh.delegate(gpu.identity.device_id, "run_shell_command",
                                                                  {"command": f"rm {victim}"}))
                asked = (await until(phone.pending_approvals))[0]
                assert asked["risk_level"] == "CONFIRM_PIN"
                phone.decide(asked["approval_id"], approve, typed)
                assert (await deleting)["success"] is approve and victim.exists() is not gone
                await until(lambda: not phone.pending_approvals())

            answers = [e for e in gpu.gate.audit.entries(200) if e["event"] == "approval"]
            assert len(answers) == len(approvals) + 2
            assert {e["approver"] for e in answers} == {phone.identity.device_id} != {hub_identity().device_id}
            assert gpu.gate.audit.verify() is None and phone.gate.audit.verify() is None
        finally:
            server.should_exit = True
            for n in (phone, gpu):
                await n.stop()
            await asyncio.gather(serving, return_exceptions=True)
    run(scenario(), timeout=60)
