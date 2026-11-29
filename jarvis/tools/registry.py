"""
Extensible Tool Registry for Jarvis.
Provides automatic schema generation for Ollama/OpenAI tool calling format,
type parsing, and safety metadata.
"""

import inspect
import json
from typing import Any, Callable, Dict, List, Optional, get_type_hints, get_origin, get_args

PYTHON_TO_JSON_TYPE = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

class ToolDefinition:
    def __init__(
        self,
        name: str,
        func: Callable,
        description: str,
        dangerous: bool = False,
        confirm_prompt: Optional[str] = None,
    ):
        self.name = name
        self.func = func
        self.description = description
        self.dangerous = dangerous
        self.confirm_prompt = confirm_prompt
        self.schema = self._build_schema()

    def _python_type_to_schema(self, py_type: Any) -> Dict[str, Any]:
        origin = get_origin(py_type)
        if origin is not None:
            args = get_args(py_type)
            # Handle Optional[T] / Union[T, None]
            if type(None) in args:
                non_none = [a for a in args if a is not type(None)]
                if non_none:
                    return self._python_type_to_schema(non_none[0])
            if origin is list:
                item_type = args[0] if args else str
                return {
                    "type": "array",
                    "items": self._python_type_to_schema(item_type)
                }
            if origin is dict:
                return {"type": "object"}

        json_type = PYTHON_TO_JSON_TYPE.get(py_type, "string")
        return {"type": json_type}

    def _build_schema(self) -> Dict[str, Any]:
        sig = inspect.signature(self.func)
        try:
            hints = get_type_hints(self.func)
        except Exception:
            hints = {}

        properties: Dict[str, Any] = {}
        required: List[str] = []

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            param_type = hints.get(param_name, str)
            prop = self._python_type_to_schema(param_type)

            # Extract docstring info for parameter description if available
            doc = inspect.getdoc(self.func) or ""
            # Parameter default check
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
            else:
                prop["default"] = param.default

            prop["description"] = f"Parameter: {param_name}"
            properties[param_name] = prop

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    def execute(self, **kwargs) -> Any:
        try:
            return self.func(**kwargs)
        except Exception as e:
            return f"Error executing tool '{self.name}': {str(e)}"


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}

    def register(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        dangerous: bool = False,
        confirm_prompt: Optional[str] = None,
    ):
        """Decorator to register a function as an agent tool."""
        def decorator(func: Callable):
            tool_name = name or func.__name__
            tool_desc = description or inspect.getdoc(func) or f"Execute {tool_name}"
            definition = ToolDefinition(
                name=tool_name,
                func=func,
                description=tool_desc.strip(),
                dangerous=dangerous,
                confirm_prompt=confirm_prompt,
            )
            self._tools[tool_name] = definition
            return func
        return decorator

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def get_schemas(self) -> List[Dict[str, Any]]:
        """Returns Ollama / OpenAI compatible tools schema list."""
        return [tool.schema for tool in self._tools.values()]

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def execute(self, name: str, arguments: Dict[str, Any]) -> Any:
        tool = self.get_tool(name)
        if not tool:
            return f"Error: Tool '{name}' not found. Available tools: {', '.join(self._tools.keys())}"
        return tool.execute(**arguments)


# Global default registry
default_registry = ToolRegistry()
register_tool = default_registry.register
