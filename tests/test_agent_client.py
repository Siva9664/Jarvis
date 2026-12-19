"""Device agent daemon: dispatch allowlist, approvals, cancel, emergency stop, backoff."""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

from agent.jarvis_agent.core.client import (
    DeviceAgentDaemon,
    backoff_delay,
    validate_dispatch,
)
from agent.jarvis_agent.core.config import AgentConfig
from security.approvals import sign_answer
from security.identity import DeviceIdentity, verify_signature
from shared.protocols import registration_message

HUB = DeviceIdentity.generate("hub")


class FakeWS:
    """Collects everything the daemon sends; never disconnects."""

    def __init__(self):
        self.sent = []
        self.new_message = asyncio.Event()

    async def send(self, raw):
        self.sent.append(json.loads(raw))
        self.new_message.set()

    def of_type(self, msg_type):
        return [m for m in self.sent if m["type"] == msg_type]

    async def wait_for(self, msg_type, timeout=5.0):
        async def _loop():
            while not self.of_type(msg_type):
                self.new_message.clear()
                await self.new_message.wait()
            return self.of_type(msg_type)[0]

        return await asyncio.wait_for(_loop(), timeout)


def make_daemon(tmp: Path) -> DeviceAgentDaemon:
    config = AgentConfig(device_id="dev-test", device_name="test-node", work_dir=tmp)
    daemon = DeviceAgentDaemon(config=config, identity=DeviceIdentity.generate("test-node"))
    daemon.executor.hub = HUB.public  # learned at registration
    return daemon


def answer(challenge, approved):
    return {"type": "approval.answer", "response": sign_answer(
        HUB, challenge["approval_id"], challenge["task_id"], challenge["action_hash"], approved).model_dump()}


def dispatch(task_id, command, tool="run_shell_command"):
    return {"type": "task.dispatch", "task_id": task_id, "tool_name": tool, "arguments": {"command": command}}


class TestDispatchValidation(unittest.TestCase):
    def test_unknown_tool_is_refused(self):
        self.assertIn("not dispatchable", validate_dispatch("rm_everything", {"command": "x"}))
        self.assertIn("not dispatchable", validate_dispatch(None, {}))

    def test_arguments_must_be_present_and_non_empty(self):
        self.assertEqual(validate_dispatch("run_shell_command", "echo"), "arguments must be an object")
        self.assertIn("command", validate_dispatch("run_shell_command", {"command": "  "}))
        self.assertIn("project_path", validate_dispatch("run_and_fix_project", {}))
        self.assertIsNone(validate_dispatch("run_shell_command", {"command": "echo hi"}))

    def test_backoff_is_bounded_and_jittered(self):
        for attempt in range(40):
            delay = backoff_delay(attempt, base=1.0, cap=60.0)
            self.assertGreaterEqual(delay, 0.0)
            self.assertLessEqual(delay, min(60.0, 2 ** attempt))


class TestDaemon(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.daemon = make_daemon(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def run_async(self, coro):
        return asyncio.run(asyncio.wait_for(coro, 20))

    def test_registration_payload_is_signed_by_device_key(self):
        payload = self.daemon._registration_payload()
        msg = registration_message(payload["device_id"], payload["signed_at"])
        self.assertTrue(verify_signature(payload["public_key"], payload["signature"], msg))
        self.assertNotIn("auth_token", payload)

    def test_undispatchable_tool_is_rejected_without_running(self):
        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, dispatch("t1", "echo hi", tool="evil_tool"))
            done = await ws.wait_for("task.completed")
            self.assertFalse(done["success"])
            self.assertIn("Rejected", done["error"])
            self.assertEqual(ws.of_type("approval.challenge"), [])

        self.run_async(scenario())

    def test_blocked_command_never_asks_for_approval(self):
        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, dispatch("t2", "rm -rf /"))
            done = await ws.wait_for("task.completed")
            self.assertFalse(done["success"])
            self.assertIn("Blocked", done["error"])
            self.assertEqual(ws.of_type("approval.challenge"), [])

        self.run_async(scenario())

    def test_approved_command_runs_and_streams_output(self):
        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, dispatch("t3", "echo jarvis-ok"))
            challenge = await ws.wait_for("approval.challenge")
            self.assertEqual(challenge["task_id"], "t3")
            self.assertEqual(challenge["action_type"], "SHELL_COMMAND")
            await self.daemon.handle_hub_message(
                ws, answer(challenge, True))
            done = await ws.wait_for("task.completed")
            self.assertTrue(done["success"], done)
            self.assertEqual(done["result"]["exit_code"], 0)
            streamed = "".join(m["content"] for m in ws.of_type("task.output_stream"))
            self.assertIn("jarvis-ok", streamed)

        self.run_async(scenario())

    def test_rejected_challenge_ends_the_task_without_running(self):
        marker = self.tmp / "ran-rejected"

        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, dispatch("t-rej", f"touch {marker}"))
            challenge = await ws.wait_for("approval.challenge")
            await self.daemon.handle_hub_message(ws, {
                "type": "approval.rejected", "approval_id": challenge["approval_id"], "code": "policy_blocked",
                "reason": "not allowed"})
            done = await ws.wait_for("task.completed")
            self.assertFalse(done["success"])
            self.assertFalse(marker.exists())

        self.run_async(scenario())

    def test_declined_command_does_not_run(self):
        marker = self.tmp / "ran"

        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, dispatch("t4", f"touch {marker}"))
            challenge = await ws.wait_for("approval.challenge")
            await self.daemon.handle_hub_message(
                ws, answer(challenge, False))
            done = await ws.wait_for("task.completed")
            self.assertFalse(done["success"])

        self.run_async(scenario())
        self.assertFalse(marker.exists())

    def test_duplicate_dispatch_runs_once(self):
        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, dispatch("t5", "echo once"))
            await self.daemon.handle_hub_message(ws, dispatch("t5", "echo once"))
            await ws.wait_for("approval.challenge")
            await asyncio.sleep(0.05)
            self.assertEqual(len(ws.of_type("approval.challenge")), 1)
            self.daemon.emergency_stop()
            await asyncio.gather(*self.daemon.running_tasks.values(), return_exceptions=True)

        self.run_async(scenario())

    @unittest.skipIf(sys.platform == "win32", "process groups are POSIX-only")
    def test_cancel_kills_running_command(self):
        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, dispatch("t6", "sleep 30"))
            challenge = await ws.wait_for("approval.challenge")
            await self.daemon.handle_hub_message(
                ws, answer(challenge, True))
            # wait until the command has started
            while not any("$ sleep 30" in m["content"] for m in ws.of_type("task.output_stream")):
                await asyncio.sleep(0.01)
            await self.daemon.handle_hub_message(ws, {"type": "task.cancel", "task_id": "t6"})
            done = await ws.wait_for("task.completed", timeout=5)
            self.assertFalse(done["success"])
            self.assertEqual(done["error"], "cancelled")

        self.run_async(scenario())

    def test_emergency_stop_refuses_new_tasks_until_resumed(self):
        async def scenario():
            ws = FakeWS()
            await self.daemon.handle_hub_message(ws, {"type": "agent.emergency_stop"})
            await self.daemon.handle_hub_message(ws, dispatch("t7", "echo hi"))
            done = await ws.wait_for("task.completed")
            self.assertFalse(done["success"])
            self.assertIn("Emergency stop", done["error"])

            await self.daemon.handle_hub_message(ws, {"type": "agent.resume"})
            self.assertFalse(self.daemon.emergency_stopped)
            await self.daemon.handle_hub_message(ws, dispatch("t8", "echo hi"))
            challenge = await ws.wait_for("approval.challenge")
            self.assertEqual(challenge["task_id"], "t8")
            self.daemon.emergency_stop()
            await asyncio.gather(*self.daemon.running_tasks.values(), return_exceptions=True)

        self.run_async(scenario())


if __name__ == "__main__":
    unittest.main()
