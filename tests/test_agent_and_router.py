import os
import tempfile
import unittest
from pathlib import Path

from agent.jarvis_agent.adapters.ubuntu_adapter import UbuntuComputeAdapter
from agent.jarvis_agent.adapters.wayland_adapter import WaylandEndeavourAdapter
from backend.app.db.database import Database
from backend.app.db.models import DBManager
from backend.app.router.device_router import DeviceRouter
from shared.protocols import DeviceRegistrationRequest


class TestAgentAndRouter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_brain.db"
        self.db = Database(self.db_path)
        self.manager = DBManager()
        self.manager.db = self.db
        self.router = DeviceRouter()
        self.router.db = self.manager

        # Onboard PC-1 (EndeavourOS / Wayland)
        self.pc1_req = DeviceRegistrationRequest(
            device_id="pc1-endeavour",
            name="PC-1 EndeavourOS Desktop",
            os_name="EndeavourOS",
            os_version="rolling",
            arch="x86_64",
            ip_address="100.64.0.1",
            cpu_cores=16,
            ram_total_mb=32768,
            has_gpu=False,
            disk_free_gb=150.0,
            capabilities=["shell", "file_io", "project_runner", "wayland_desktop", "wayland_clipboard"],
            cluster_secret=os.environ["JARVIS_CLUSTER_SECRET"],
        )
        self.manager.register_or_update_device(self.pc1_req)

        # Onboard PC-2 (Ubuntu 24.04 Compute Host with RTX 5070)
        self.pc2_req = DeviceRegistrationRequest(
            device_id="pc2-ubuntu-gpu",
            name="PC-2 Ubuntu Compute Server",
            os_name="Ubuntu",
            os_version="24.04",
            arch="x86_64",
            ip_address="100.64.0.2",
            cpu_cores=16,
            ram_total_mb=32768,
            has_gpu=True,
            gpu_name="NVIDIA GeForce RTX 5070",
            disk_free_gb=500.0,
            capabilities=["shell", "file_io", "project_runner", "nvidia_gpu", "cuda_acceleration", "docker_container_runner"],
            cluster_secret=os.environ["JARVIS_CLUSTER_SECRET"],
        )
        self.manager.register_or_update_device(self.pc2_req)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_routing_by_gpu_requirement(self):
        chosen_id, reason = self.router.select_device(requires_gpu=True)
        self.assertEqual(chosen_id, "pc2-ubuntu-gpu")
        self.assertIn("PC-2 Ubuntu Compute Server", reason)

    def test_routing_by_wayland_capability(self):
        chosen_id, reason = self.router.select_device(required_capabilities=["wayland_desktop"])
        self.assertEqual(chosen_id, "pc1-endeavour")
        self.assertIn("PC-1 EndeavourOS Desktop", reason)

    def test_explicit_device_selection(self):
        chosen_id, reason = self.router.select_device(preferred_device_id="pc1-endeavour")
        self.assertEqual(chosen_id, "pc1-endeavour")

        # Explicit device with unmet capability should fail cleanly
        chosen_id, reason = self.router.select_device(
            preferred_device_id="pc1-endeavour",
            required_capabilities=["cuda_acceleration"]
        )
        self.assertIsNone(chosen_id)
        self.assertIn("lacks required capabilities", reason)

    def test_adapters_vitals(self):
        wayland_adapter = WaylandEndeavourAdapter()
        vitals1 = wayland_adapter.get_system_vitals()
        self.assertIn("cpu_percent", vitals1)
        self.assertIn("ram_total_mb", vitals1)

        ubuntu_adapter = UbuntuComputeAdapter()
        caps = ubuntu_adapter.get_capabilities()
        self.assertIn("heavy_compute", caps)

if __name__ == "__main__":
    unittest.main()
