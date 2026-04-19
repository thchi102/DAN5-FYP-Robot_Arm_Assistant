
import sys
import os

# Add the directory to sys.path
sys.path.append(os.path.abspath("app-interface"))

from llm_client import LLMClient

print("Testing LLMClient invocation...")

try:
    client = LLMClient()
    # Simple message that requires a search
    response = client.invoke_with_tools("Who won the 2024 Super Bowl?", max_iterations=2)
    print(f"Final Response: {response.get('response')}")
    print(f"Tool Calls: {response.get('tool_calls')}")
except Exception as e:
    print(f"Test Exception: {e}")
