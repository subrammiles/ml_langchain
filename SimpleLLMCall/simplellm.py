import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

# One line picks the provider and model:
#   "ollama:llama3.1:8b"   local and free (needs `ollama serve` and `ollama pull llama3.1:8b`)
#   "openai:gpt-4o-mini"   needs OPENAI_API_KEY and `pip install langchain-openai`
# Set LLM_MODEL in your environment to switch without editing code.
llm = init_chat_model(os.getenv("LLM_MODEL", "ollama:llama3.1:8b"))

response = llm.invoke([
    HumanMessage(content="Explain machine learning simply.")
])

print(response.content)
