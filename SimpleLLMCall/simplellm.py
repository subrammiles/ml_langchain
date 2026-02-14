from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

llm = ChatOpenAI(model="gpt-4o-mini")

response = llm.invoke([
    HumanMessage(content="Explain machine learning simply.")
])

print(response.content)
