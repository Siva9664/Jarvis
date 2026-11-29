import unittest
from jarvis.core.safety import SafetyManager, RiskLevel

class TestSafetyManager(unittest.TestCase):
    def setUp(self):
        self.safety = SafetyManager(mode="standard")

    def test_block_critical_destructive_command(self):
        risk, reason = self.safety.evaluate("run_shell_command", {"command": "rm -rf /"})
        self.assertEqual(risk, RiskLevel.BLOCKED)

    def test_block_fork_bomb(self):
        risk, reason = self.safety.evaluate("run_shell_command", {"command": ":(){ :|:& };:"})
        self.assertEqual(risk, RiskLevel.BLOCKED)

    def test_confirmation_required_for_dangerous_command(self):
        risk, reason = self.safety.evaluate("run_shell_command", {"command": "rm file.txt"}, is_dangerous_flag=True)
        self.assertEqual(risk, RiskLevel.CONFIRMATION_REQUIRED)

    def test_safe_read_evaluation(self):
        risk, reason = self.safety.evaluate("read_file", {"file_path": "hello.txt"}, is_dangerous_flag=False)
        self.assertEqual(risk, RiskLevel.SAFE)

    def test_custom_confirmation_hook(self):
        def reject_all(tool, args):
            return False

        custom_safety = SafetyManager(mode="standard", confirmation_hook=reject_all)
        authorized, msg = custom_safety.authorize("write_file", {"file_path": "a.txt"}, is_dangerous_flag=True)
        self.assertFalse(authorized)

if __name__ == "__main__":
    unittest.main()
