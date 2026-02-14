from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

# Define tool
def multiply(numbers: str):
    a, b = map(int, numbers.split(","))
    return str(a * b)

tools = [
    Tool(
        name="Multiplier",
        func=multiply,
        description="Multiply two numbers separated by comma"
    )
]

# LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Pull default ReAct prompt
prompt = hub.pull("hwchase17/react")

# Create agent
agent = create_react_agent(llm, tools, prompt)

# Create executor
agent_executor = AgentExecutor(agent=agent, tools=tools)

# Run
result = agent_executor.invoke({"input": "What is 5,6 multiplied?"})

print(result["output"])
