import unittest
from jarvis.tools.registry import ToolRegistry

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

if __name__ == "__main__":
    unittest.main()
