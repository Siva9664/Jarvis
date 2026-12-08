import tempfile
import unittest
from pathlib import Path

from agent.jarvis_agent.coding.multi_runner import UniversalProjectRunner


class TestMultiRunner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.project_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_inspect_python_django(self):
        (self.project_path / "manage.py").write_text("# Django manage.py")
        runner = UniversalProjectRunner(str(self.project_path))
        info = runner.inspect()
        self.assertEqual(info.language, "python")
        self.assertEqual(info.framework, "django")
        self.assertEqual(info.detected_command, "python3 manage.py test")

    def test_inspect_node_typescript_react(self):
        (self.project_path / "package.json").write_text('{"name": "test-app"}')
        (self.project_path / "tsconfig.json").write_text('{}')
        (self.project_path / "vite.config.ts").write_text('export default {}')
        runner = UniversalProjectRunner(str(self.project_path))
        info = runner.inspect()
        self.assertEqual(info.language, "javascript/typescript")
        self.assertEqual(info.framework, "react")
        self.assertEqual(info.dependency_manager, "npm")

    def test_inspect_rust(self):
        (self.project_path / "Cargo.toml").write_text('[package]\nname = "test_rust"')
        runner = UniversalProjectRunner(str(self.project_path))
        info = runner.inspect()
        self.assertEqual(info.language, "rust")
        self.assertEqual(info.detected_command, "cargo test")

    def test_inspect_go(self):
        (self.project_path / "go.mod").write_text('module test_go\n\ngo 1.22')
        runner = UniversalProjectRunner(str(self.project_path))
        info = runner.inspect()
        self.assertEqual(info.language, "go")
        self.assertEqual(info.detected_command, "go test ./...")

    def test_inspect_docker(self):
        (self.project_path / "Dockerfile").write_text('FROM alpine')
        runner = UniversalProjectRunner(str(self.project_path))
        info = runner.inspect()
        self.assertEqual(info.language, "docker")
        self.assertEqual(info.detected_command, "docker build -t test-build .")

if __name__ == "__main__":
    unittest.main()
