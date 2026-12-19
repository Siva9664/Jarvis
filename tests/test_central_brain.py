import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_config
from backend.app.db.database import Database
from backend.app.db.models import DBManager
from backend.app.main import app


class TestCentralBrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_db_path = Path(cls.temp_dir.name) / "test_brain.db"
        # Override config db
        config = get_config()
        config.data_dir = Path(cls.temp_dir.name)
        config.db_name = "test_brain.db"

        cls.db = Database(cls.test_db_path)
        cls.manager = DBManager()
        cls.manager.db = cls.db
        cls.client = TestClient(app)
        token = cls.client.post(
            "/api/auth/client-token", json={"cluster_secret": get_config().cluster_secret, "client_name": "test"}
        ).json()["token"]
        cls.client.headers["Authorization"] = f"Bearer {token}"

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_health_check(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "healthy")

    def test_device_registration_api(self):
        payload = {
            "device_id": "pc1-endeavour-test",
            "name": "PC-1 EndeavourOS",
            "os_name": "EndeavourOS",
            "os_version": "rolling",
            "arch": "x86_64",
            "ip_address": "100.64.0.1",
            "cpu_cores": 16,
            "ram_total_mb": 32768,
            "has_gpu": False,
            "disk_free_gb": 120.0,
            "capabilities": ["shell", "project_runner"],
            "cluster_secret": get_config().cluster_secret,
        }
        resp = self.client.post("/api/devices/register", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertIn("auth_token", data)

        # Retrieve device
        dev_resp = self.client.get(f"/api/devices/{payload['device_id']}")
        self.assertEqual(dev_resp.status_code, 200)
        self.assertEqual(dev_resp.json()["name"], "PC-1 EndeavourOS")

    def test_task_creation_and_listing(self):
        task_payload = {
            "title": "Test Task 1",
            "description": "Run unit test suite",
            "required_capabilities": ["shell"],
            "session_id": "sess-test",
        }
        resp = self.client.post("/api/tasks", json=task_payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("task_id", data)

        # List tasks
        list_resp = self.client.get("/api/tasks")
        self.assertEqual(list_resp.status_code, 200)
        tasks = list_resp.json()
        self.assertTrue(any(t["task_id"] == data["task_id"] for t in tasks))

    def test_memory_facts_api(self):
        fact = {"key": "favorite_editor", "value": "KDE Kate / VS Code", "category": "preferences"}
        post_resp = self.client.post("/api/memory/facts", json=fact)
        self.assertEqual(post_resp.status_code, 200)

        get_resp = self.client.get("/api/memory/facts")
        self.assertEqual(get_resp.status_code, 200)
        facts = get_resp.json()
        self.assertTrue(any(f["key"] == "favorite_editor" for f in facts))

if __name__ == "__main__":
    unittest.main()
