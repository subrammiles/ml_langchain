"""A tool-using agent with LangChain 1.0's create_agent.

(Older tutorials use create_react_agent + AgentExecutor + hub.pull; those were
removed in LangChain 1.0. create_agent runs the same loop: the model decides
to call a tool, the tool runs, the result goes back to the model, repeat.)
"""
import os

from langchain.agents import create_agent
from langchain.tools import tool


# Define tools: the docstring and type hints tell the model what each tool does
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two whole numbers."""
    return a + b


# The model must support tool calling (llama3.1, qwen2.5, gpt-4o-mini, ...)
agent = create_agent(
    model=os.getenv("LLM_MODEL", "ollama:llama3.1:8b"),
    tools=[multiply, add],
    system_prompt="You are a careful assistant. Use the tools for arithmetic.",
)

# Run
result = agent.invoke({"messages": [{"role": "user", "content": "What is 5 multiplied by 6, plus 10?"}]})

# The message list shows each step the agent took
for message in result["messages"]:
    if message.type == "ai" and message.tool_calls:
        for call in message.tool_calls:
            print(f"Agent calls {call['name']}({call['args']})")
    elif message.type == "tool":
        print(f"Tool returned: {message.content}")

print("Final answer:", result["messages"][-1].content)
