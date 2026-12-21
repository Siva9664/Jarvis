import sys
import tempfile
import unittest
from pathlib import Path

from agent.jarvis_agent.coding.fixer import AutonomousFixer
from agent.jarvis_agent.coding.runner import ProjectRunner
from tests.test_workspace import make_repo


class TestCodingEngine(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.project_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_project_commands_are_specific_to_the_requested_action(self):
        runner = ProjectRunner(str(self.project_path))
        package = self.project_path / "package.json"
        package.write_text('{"scripts":{"dev":"vite","build":"tsc && vite build"}}')
        self.assertEqual(runner.command_for("run"), "npm run dev")
        self.assertIsNone(runner.command_for("test"))
        self.assertIsNone(runner.command_for("deploy"))
        package.write_text('{"scripts":{"start":"node index.js","dev":"vite","test":"vitest"}}')
        self.assertEqual(runner.command_for("run"), "npm start")
        self.assertEqual(runner.command_for("test"), "npm test")
        (self.project_path / "main.py").touch()
        self.assertEqual(runner.command_for("test"), "npm test")
        self.assertIsNone(runner.command_for("run"))
        (self.project_path / "pyproject.toml").touch()
        self.assertIsNone(runner.command_for("test"))

    def test_invalid_package_scripts_do_not_select_commands(self):
        runner = ProjectRunner(str(self.project_path))
        for manifest in ('[]', 'invalid', '{"scripts":["test"]}', '{"scripts":{"test":false,"dev":" "}}'):
            (self.project_path / "package.json").write_text(manifest)
            self.assertIsNone(runner.command_for("test"))
            self.assertIsNone(runner.command_for("run"))

    def test_project_detection(self):
        # Create a sample python script
        script_file = self.project_path / "main.py"
        script_file.write_text("print('hello world')")

        runner = ProjectRunner(str(self.project_path))
        meta = runner.detect_project_type()
        self.assertEqual(meta["type"], "python")
        self.assertEqual(meta["default_command"], "python3 main.py")

        res = runner.run()
        self.assertTrue(res.success)
        self.assertIn("hello world", res.stdout)

    def test_error_capture(self):
        broken_file = self.project_path / "broken.py"
        broken_file.write_text("def divide():\n    return 10 / 0\ndivide()\n")

        runner = ProjectRunner(str(self.project_path))
        res = runner.run(command="python3 broken.py")
        self.assertFalse(res.success)
        self.assertIsNotNone(res.error_summary)
        self.assertIn("ZeroDivisionError", res.error_summary)

    def test_autonomous_fixer_flow(self):
        # Create a mock client that returns the fixed code
        class MockLLMClient:
            model = "mock-model"
            def chat(self, messages, **kwargs):
                return {
                    "message": {
                        "role": "assistant",
                        "content": "```python\ndef divide():\n    return 10 / 2\nif __name__ == '__main__':\n    print(divide())\n```"
                    }
                }

        broken_file = self.project_path / "calc.py"
        broken_file.write_text("def divide():\n    return 10 / 0\nif __name__ == '__main__':\n    print(divide())\n")

        make_repo(self.project_path)

        def perform(tool, arguments, run, untrusted=False):  # stands in for the policy gate
            steps.append((tool, untrusted))
            return run()

        steps = []
        fixer = AutonomousFixer(str(self.project_path), client=MockLLMClient(), perform=perform)
        result = fixer.fix_and_verify(command="python3 calc.py", max_iterations=2, verbose=False)

        self.assertTrue(result["success"])
        self.assertIn("5.0", result["final_output"])
        self.assertEqual(len(result["changes"]), 1)
        self.assertIn("10 / 0", broken_file.read_text())  # fixed on a branch, not here
        self.assertEqual(steps, [("run_project_command", False), ("write_file", True), ("run_project_command", False)])

if __name__ == "__main__":
    unittest.main()


def test_the_model_is_told_the_whole_expected_value(tmp_path, monkeypatch):
    """Cut to 80 columns this read: assert 'blue_shoes' == 'blue..."""
    monkeypatch.setenv("COLUMNS", "80")
    (tmp_path / "slug.py").write_text("def slug(title):\n    return title.lower().replace(' ', '_')\n")
    (tmp_path / "test_shop.py").write_text(
        "from slug import slug\n\n\ndef test_slug():\n    assert slug('Blue Shoes') == 'blue-shoes'\n")
    result = ProjectRunner(str(tmp_path)).run(f"{sys.executable} -m pytest")
    assert "'blue_shoes' == 'blue-shoes'" in result.error_summary
