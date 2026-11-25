"""LCEL (LangChain Expression Language): connect steps with the | operator.

Prompts, models, parsers, and plain Python functions are all "Runnables".
`a | b` makes a new Runnable that feeds a's output into b. Every chain gets
invoke / stream / batch for free.
"""
import os

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

llm = init_chat_model(os.getenv("LLM_MODEL", "ollama:llama3.1:8b"), temperature=0)

# 1) The basic chain: prompt -> model -> parser (AIMessage -> plain string)
summarise = (
    ChatPromptTemplate.from_template("Summarise in one sentence:\n\n{text}")
    | llm
    | StrOutputParser()
)
article = ("Electric cars are becoming cheaper as battery prices fall. Several countries "
           "plan to stop selling new petrol cars by 2035, and charging networks are growing fast.")
print("Summary:", summarise.invoke({"text": article}))

# 2) Chain chains: the output of one becomes the input of the next
translate = (
    ChatPromptTemplate.from_template("Translate to French. Reply with the translation only:\n\n{text}")
    | llm
    | StrOutputParser()
)
summary_in_french = {"text": summarise} | translate   # a dict runs each value, builds the input
print("\nSummary in French:", summary_in_french.invoke({"text": article}))

# 3) RunnableParallel: run several chains on the same input at once
keywords = (
    ChatPromptTemplate.from_template("List 3 keywords for this text, comma separated, nothing else:\n\n{text}")
    | llm
    | StrOutputParser()
)
both = RunnableParallel(summary=summarise, keywords=keywords)
result = both.invoke({"text": article})
print("\nParallel results:", result)

# 4) RunnableLambda: any Python function as a step
word_count = RunnableLambda(lambda s: f"{s}  ({len(s.split())} words)")
print("\nWith a Python step:", (summarise | word_count).invoke({"text": article}))

# 5) RunnablePassthrough: pass the input along unchanged (common in RAG chains)
#    .assign() adds new keys while keeping the existing ones
enrich = RunnablePassthrough.assign(summary=summarise)
print("\nassign() keeps the input and adds a key:", list(enrich.invoke({"text": article}).keys()))

# 6) Batch and stream work on the whole chain
texts = [{"text": "The meeting is moved to Friday at 3pm in room B."},
         {"text": "Our sales grew 20% this quarter thanks to the new product line."}]
print("\nBatch:", summarise.batch(texts))
print("Stream: ", end="")
for piece in summarise.stream({"text": article}):
    print(piece, end="", flush=True)
print()

# Inspect the structure of a chain
print("\nChain steps:", [type(step).__name__ for step in summarise.steps])
