"""Chat prompt templates: system + user messages, placeholders, and few-shot examples.

Templates keep prompts reusable and separate the fixed instructions from the
values that change on each call.
"""
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate, MessagesPlaceholder

llm = init_chat_model(os.getenv("LLM_MODEL", "ollama:llama3.1:8b"), temperature=0)

# 1) System + human messages with variables
tutor = ChatPromptTemplate.from_messages([
    ("system", "You are a patient tutor for {audience}. Answer in at most {sentences} sentences."),
    ("human", "Explain {topic}."),
])
print("Variables the template needs:", tutor.input_variables)
messages = tutor.format_messages(audience="10-year-olds", sentences=2, topic="gravity")
for m in messages:
    print(f"[{m.type}] {m.content}")
print("Answer:", llm.invoke(messages).content)

# 2) partial(): fix some variables now, fill the rest later
kids_tutor = tutor.partial(audience="10-year-olds", sentences=2)
print("\nPartial template still needs:", kids_tutor.input_variables)

# 3) MessagesPlaceholder: insert a list of earlier messages (chat history)
with_history = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Be brief."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
history = [HumanMessage("My name is Asha."), AIMessage("Nice to meet you, Asha!")]
answer = llm.invoke(with_history.format_messages(history=history, question="What is my name?"))
print("\nWith history:", answer.content)

# 4) Few-shot: show examples of the exact format you want
examples = [
    {"review": "Arrived broken and support never replied.", "output": "negative | delivery, support"},
    {"review": "Great sound, battery lasts all week!", "output": "positive | sound, battery"},
]
example_prompt = ChatPromptTemplate.from_messages([("human", "{review}"), ("ai", "{output}")])
few_shot = ChatPromptTemplate.from_messages([
    ("system", "Classify the review as 'sentiment | topics'. Reply with that line only."),
    FewShotChatMessagePromptTemplate(examples=examples, example_prompt=example_prompt),
    ("human", "{review}"),
])
review = "The screen is gorgeous but it was expensive."
print("\nFew-shot result:", llm.invoke(few_shot.format_messages(review=review)).content)
# Examples are often the most reliable way to control output style.
