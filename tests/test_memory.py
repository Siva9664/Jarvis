import tempfile
import unittest
from pathlib import Path

from agent.jarvis_agent.memory.sqlite_memory import SQLiteMemory


class TestSQLiteMemory(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_memory.db"
        self.memory = SQLiteMemory(db_path=self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_message_history(self):
        self.memory.add_message("session_1", "user", "Hello Jarvis")
        self.memory.add_message("session_1", "assistant", "Hello! How can I help?")

        messages = self.memory.get_messages("session_1")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[0]["content"], "Hello Jarvis")
        self.assertEqual(messages[1]["role"], "assistant")

    def test_facts_storage_and_search(self):
        self.memory.set_fact("preferred_language", "Python", category="preferences")
        self.memory.set_fact("editor", "VS Code", category="tools")

        val = self.memory.get_fact("preferred_language")
        self.assertEqual(val, "Python")

        results = self.memory.search_facts("language")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["key"], "preferred_language")

    def test_history_returns_latest_messages_not_oldest(self):
        for i in range(40):
            self.memory.add_message("long", "user", f"msg {i}")
        latest = self.memory.get_messages("long", limit=5)
        self.assertEqual([m["content"] for m in latest], [f"msg {i}" for i in range(35, 40)])

    def test_like_wildcards_are_literal_and_secrets_scrubbed(self):
        self.memory.set_fact("disk", "100% full")
        self.memory.set_fact("other", "nothing")
        self.assertEqual([r["key"] for r in self.memory.search_facts("%")], ["disk"])
        self.assertEqual(self.memory.search_facts("_"), [])
        self.memory.add_message("s", "user", "my password: hunter2xyz")
        self.assertNotIn("hunter2xyz", self.memory.get_messages("s")[0]["content"])


if __name__ == "__main__":
    unittest.main()
