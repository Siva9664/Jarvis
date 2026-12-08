import unittest

from agent.jarvis_agent.tools.registry import ToolRegistry


class TestToolRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()

    def test_register_and_schema(self):
        @self.registry.register(name="add_numbers", description="Add two numbers together")
        def add(a: int, b: int) -> int:
            return a + b

        schemas = self.registry.get_schemas()
        self.assertEqual(len(schemas), 1)
        func_schema = schemas[0]["function"]
        self.assertEqual(func_schema["name"], "add_numbers")
        self.assertEqual(func_schema["description"], "Add two numbers together")
        self.assertIn("a", func_schema["parameters"]["properties"])
        self.assertIn("b", func_schema["parameters"]["properties"])
        self.assertEqual(func_schema["parameters"]["properties"]["a"]["type"], "integer")

    def test_execute_tool(self):
        @self.registry.register()
        def multiply(x: int, y: int) -> int:
            return x * y

        result = self.registry.execute("multiply", {"x": 3, "y": 7})
        self.assertEqual(result, 21)

    def test_missing_tool(self):
        res = self.registry.execute("non_existent", {})
        self.assertTrue("Error: Tool 'non_existent' not found" in res)



def test_dev_cli_registry_is_populated():
    """Importing the dev CLI must register the agent's tools.

    Registration happens through side-effect imports in local_agent.py; if a
    linter or refactor drops them, the CLI silently runs with zero tools.
    """
    import main  # noqa: F401  (the dev CLI entry module)
    from agent.jarvis_agent.tools.registry import default_registry

    tools = set(default_registry.list_tools())
    expected = {
        "run_shell_command", "read_file", "write_file", "list_directory",  # system_tools
        "remember_fact", "recall_facts",
        "mouse_click", "type_text", "take_screenshot",  # gui_tools
        "run_and_fix_project",  # coding.fixer
    }
    missing = expected - tools
    assert not missing, f"tools not registered: {sorted(missing)}"
    assert len(default_registry.get_schemas()) == len(tools)
