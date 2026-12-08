"""
Live integration test with local Ollama service.
"""

from agent.jarvis_agent.core.local_agent import JarvisAgent
from agent.jarvis_agent.core.settings import get_settings


def test_live_agent():
    print("Testing Jarvis with local Ollama...")
    settings = get_settings()
    settings.default_model = "qwen3:8b"

    agent = JarvisAgent(safety_mode="permissive")
    print(f"Connecting to model: {agent.client.model}")
    print(f"Available tools: {agent.registry.list_tools()}")

    response = agent.handle_message(
        "Remember that my favorite programming language is Rust, using the remember_fact tool.",
        on_status_update=lambda s: print(f"  [Status] {s}")
    )
    print(f"\nResponse from Jarvis:\n{response}\n")

    # Verify memory
    fact = agent.memory.get_fact("favorite programming language") or agent.memory.get_fact("favorite_programming_language") or agent.memory.search_facts("Rust")
    print(f"Memory check: {fact}")

if __name__ == "__main__":
    test_live_agent()
