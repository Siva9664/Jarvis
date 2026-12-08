import tempfile
import unittest
from pathlib import Path

from agent.jarvis_agent.automation.browser_control import BrowserController
from agent.jarvis_agent.automation.wayland_control import WaylandDesktopControl
from backend.app.memory.semantic_store import SemanticMemoryStore, scrub_sensitive_credentials


class TestAutomationAndMemory(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_semantic.db"
        self.store = SemanticMemoryStore(db_path=self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_credential_scrubbing(self):
        secret_text = "Here is my secret token: ghp_123456789012345678901234567890123456 and password='supersecretpass123'"
        scrubbed = scrub_sensitive_credentials(secret_text)
        self.assertNotIn("ghp_123456789012345678901234567890123456", scrubbed)
        self.assertNotIn("supersecretpass123", scrubbed)
        self.assertIn("[REDACTED_CREDENTIAL]", scrubbed)

    def test_memory_crud_and_relevance(self):
        self.store.add_memory(
            memory_id="mem-1",
            content="User uses EndeavourOS with KDE Plasma Wayland as PC-1 workstation.",
            category="environment",
        )
        self.store.add_memory(
            memory_id="mem-2",
            content="PC-2 is an Ubuntu 24.04 compute server with an NVIDIA RTX 5070 GPU.",
            category="hardware",
        )

        results = self.store.search_memories("RTX 5070 GPU")
        self.assertTrue(len(results) > 0)
        self.assertEqual(results[0]["id"], "mem-2")

        deleted = self.store.delete_memory("mem-1")
        self.assertTrue(deleted)
        self.assertEqual(len(self.store.search_memories("EndeavourOS")), 0)

    def test_wayland_control_capabilities(self):
        ctrl = WaylandDesktopControl()
        caps = ctrl.get_capabilities()
        self.assertIn("wayland_active", caps)
        self.assertIn("screenshot_grim", caps)

    def test_browser_controller(self):
        bc = BrowserController(headless=True)
        # Should cleanly report capability without crashing
        self.assertIsInstance(bc.is_playwright_installed, bool)

if __name__ == "__main__":
    unittest.main()
