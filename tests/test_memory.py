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

if __name__ == "__main__":
    unittest.main()
