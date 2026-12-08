import os
import tempfile
import unittest
from pathlib import Path

from backend.app.db.database import Database
from backend.app.db.models import DBManager
from shared.constants import TaskStatus
from shared.protocols import DeviceHeartbeat, DeviceMetrics, DeviceRegistrationRequest


class TestDBAndProtocols(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_brain.db"
        self.db = Database(self.db_path)
        self.manager = DBManager()
        self.manager.db = self.db

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_device_registration_and_heartbeat(self):
        req = DeviceRegistrationRequest(
            device_id="pc1-endeavour",
            name="PC-1 EndeavourOS",
            os_name="EndeavourOS",
            os_version="rolling",
            arch="x86_64",
            ip_address="100.64.0.1",
            cpu_cores=16,
            ram_total_mb=32768,
            has_gpu=False,
            disk_free_gb=150.0,
            capabilities=["shell", "wayland_gui", "project_runner"],
            cluster_secret=os.environ["JARVIS_CLUSTER_SECRET"],
        )
        dev = self.manager.register_or_update_device(req)
        self.assertEqual(dev["device_id"], "pc1-endeavour")
        self.assertEqual(dev["status"], "online")
        self.assertIn("wayland_gui", dev["capabilities"])

        # Send heartbeat
        hb = DeviceHeartbeat(
            device_id="pc1-endeavour",
            timestamp=1234567.0,
            metrics=DeviceMetrics(
                cpu_percent=15.5,
                ram_used_mb=8192,
                disk_free_gb=149.5,
                active_workloads=1,
            )
        )
        self.manager.update_heartbeat(hb)
        updated_dev = self.manager.get_device("pc1-endeavour")
        self.assertEqual(updated_dev["disk_free_gb"], 149.5)

    def test_task_lifecycle_and_approvals(self):
        # Register device first to satisfy FK constraint
        req = DeviceRegistrationRequest(
            device_id="pc1-endeavour",
            name="PC-1",
            os_name="EndeavourOS",
            os_version="rolling",
            arch="x86_64",
            ip_address="100.64.0.1",
            cpu_cores=8,
            ram_total_mb=16384,
            disk_free_gb=100.0,
            cluster_secret=os.environ["JARVIS_CLUSTER_SECRET"],
        )
        self.manager.register_or_update_device(req)

        task = self.manager.create_task(
            task_id="task-001",
            session_id="session-1",
            title="Compile Project",
            status=TaskStatus.CREATED,
        )
        self.assertEqual(task["status"], "CREATED")

        self.manager.update_task_status("task-001", TaskStatus.EXECUTING, device_id="pc1-endeavour")
        self.assertEqual(self.manager.get_task("task-001")["status"], "EXECUTING")

        appr = self.manager.create_approval(
            approval_id="appr-1",
            task_id="task-001",
            device_id="pc1-endeavour",
            action_type="SHELL_COMMAND",
            description="Run rm -rf ./dist",
            payload={"cmd": "rm -rf ./dist"},
        )
        self.assertEqual(appr["status"], "PENDING")

        self.manager.resolve_approval("appr-1", approved=True)
        self.assertEqual(self.manager.get_approval("appr-1")["status"], "APPROVED")

if __name__ == "__main__":
    unittest.main()
