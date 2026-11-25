"""Chat models: messages, invoke / stream / batch, settings, and token usage.

Every LangChain chat model (OpenAI, Anthropic, Ollama, ...) has the same
interface, so you can switch providers without changing the rest of the code.
"""
import os
import time

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

MODEL = os.getenv("LLM_MODEL", "ollama:llama3.1:8b")
llm = init_chat_model(MODEL, temperature=0)  # temperature 0 = most predictable
print("Model:", MODEL)

# 1) Messages have roles: system (instructions), human (user), ai (model)
messages = [
    SystemMessage("You are a concise assistant. Answer in one sentence."),
    HumanMessage("What is an API?"),
]
response = llm.invoke(messages)
print("\nResponse type:", type(response).__name__)
print("Content:", response.content)

# The response carries metadata, including token counts (what APIs bill for)
if response.usage_metadata:
    print("Token usage:", response.usage_metadata)

# Shorthand: plain strings and (role, text) tuples also work
print("\nFrom a string:", llm.invoke("Name one primary colour. One word.").content)

# 2) Conversation: the model has no memory, so send the history yourself
conversation = [
    SystemMessage("Be brief."),
    HumanMessage("My favourite fruit is mango."),
    AIMessage("Mango is a great choice!"),
    HumanMessage("What is my favourite fruit?"),
]
print("With history:", llm.invoke(conversation).content)

# 3) Streaming: print tokens as they arrive (better experience in chat apps)
print("\nStreaming: ", end="")
for chunk in llm.stream("Count from 1 to 5, separated by commas."):
    print(chunk.content, end="", flush=True)
print()

# 4) Batch: send several independent requests in one call (run in parallel)
questions = ["Capital of Japan? One word.", "Capital of Italy? One word.", "Capital of Peru? One word."]
start = time.perf_counter()
answers = llm.batch(questions)
print(f"\nBatch ({time.perf_counter() - start:.1f}s):", [a.content.strip() for a in answers])

# 5) Settings: temperature controls randomness
story = "Write a one-line opening sentence for a story about a lighthouse. Reply with the sentence only."
for temperature in [0, 1.0]:
    model = init_chat_model(MODEL, temperature=temperature)
    print(f"\ntemperature={temperature}, same prompt 3 times:")
    for _ in range(3):
        print(" -", model.invoke(story).content.strip())
# 0 -> the same answer every time (good for facts, extraction, tests)
# 1 -> varied answers (good for brainstorming and creative writing)

# Other common settings: max_tokens (limit reply length), timeout, max_retries.
# Async versions exist for every method: ainvoke, astream, abatch.
