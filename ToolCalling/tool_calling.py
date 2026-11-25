"""Tool calling step by step: what an agent does under the hood.

1. Give the model tool descriptions (bind_tools).
2. The model replies with tool_calls (which tool, which arguments) instead of text.
3. YOUR code runs the tool and sends the result back as a ToolMessage.
4. The model uses the result to write the final answer.
The model never runs code itself; it only asks.
"""
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

llm = init_chat_model(os.getenv("LLM_MODEL", "ollama:llama3.1:8b"), temperature=0)

FAKE_WEATHER = {"pune": "31°C, sunny", "london": "12°C, light rain", "tokyo": "18°C, cloudy"}
FAKE_ORDERS = {"A100": "shipped on 2025-06-01, arriving 2025-06-04", "B200": "processing"}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return FAKE_WEATHER.get(city.lower(), "No data for that city.")


@tool
def get_order_status(order_id: str) -> str:
    """Look up the delivery status of an order by its ID, e.g. 'A100'."""
    return FAKE_ORDERS.get(order_id.upper(), "Order not found.")


tools = [get_weather, get_order_status]
tools_by_name = {t.name: t for t in tools}

# What the model receives about a tool: name, description, argument schema
print("Tool schema:", get_weather.name, "|", get_weather.description, "|", get_weather.args)

llm_with_tools = llm.bind_tools(tools)


def ask(question):
    print(f"\nUser: {question}")
    messages = [
        # Without this, small models sometimes describe tools instead of
        # answering questions that need no tool.
        SystemMessage("Use a tool only when the question needs one. "
                      "Otherwise answer directly in plain language."),
        HumanMessage(question),
    ]
    ai_msg = llm_with_tools.invoke(messages)
    messages.append(ai_msg)

    if not ai_msg.tool_calls:  # the model chose to answer directly
        print("Model answered without tools:", ai_msg.content)
        return

    for call in ai_msg.tool_calls:
        print(f"Model requests: {call['name']}({call['args']})")
        result = tools_by_name[call["name"]].invoke(call["args"])  # WE run the tool
        print(f"Tool result: {result}")
        messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    final = llm_with_tools.invoke(messages)  # model writes the answer from the results
    print("Final answer:", final.content)


ask("What's the weather like in Tokyo?")
ask("Where is my order a100?")
ask("Compare the weather in Pune and London.")   # may request two tools at once
ask("What is 2 + 2?")                             # no tool needed

# Agents (SimpleAgent/, LangGraphBasics/) automate this loop and repeat it
# until the model stops asking for tools.
# Safety: tools can do real things (send emails, delete files). Validate the
# arguments, limit permissions, and ask a human before risky actions.
