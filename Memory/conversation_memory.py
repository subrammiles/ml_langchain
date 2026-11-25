"""Conversation memory: chat models are stateless, so memory = what you resend.

1) Keep a message list yourself.
2) Trim it so long chats fit the model's context window (and cost less).
3) Let an agent remember per conversation with a checkpointer + thread_id.
"""
import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langgraph.checkpoint.memory import InMemorySaver

MODEL = os.getenv("LLM_MODEL", "ollama:llama3.1:8b")
llm = init_chat_model(MODEL, temperature=0)

# 1) Manual memory: append every turn to a list
history = [SystemMessage("You are a friendly assistant. Keep answers to one sentence.")]
for user_text in ["Hi, I'm Ravi and I live in Chennai.",
                  "I'm planning a trip next month.",
                  "Which city do I live in, and what is my name?"]:
    history.append(HumanMessage(user_text))
    reply = llm.invoke(history)
    history.append(reply)
    print(f"User: {user_text}\nAI:   {reply.content}\n")

# 2) Trimming: keep only the most recent messages (plus the system message)
long_history = [SystemMessage("Be brief.")]
for i in range(1, 21):
    long_history += [HumanMessage(f"Fact {i}: item {i} costs {i * 10} rupees."), AIMessage("Noted.")]
trimmed = trim_messages(
    long_history,
    strategy="last",          # keep the newest messages
    token_counter=len,        # count messages (use the model for real token counts)
    max_tokens=7,             # keep at most 7 messages
    include_system=True,      # always keep the system message
    start_on="human",         # do not start with an orphaned AI reply
)
print(f"Trimmed {len(long_history)} messages -> {len(trimmed)}:")
for m in trimmed:
    print(f"  [{m.type}] {m.content}")
# Other strategies: summarise old messages into one, or store facts in a database.

# 3) Agent memory with a checkpointer: state is saved per thread_id
agent = create_agent(model=MODEL, tools=[], checkpointer=InMemorySaver(),
                     system_prompt="You are a friendly assistant. Be brief.")
alice = {"configurable": {"thread_id": "alice"}}
bob = {"configurable": {"thread_id": "bob"}}


def say(config, text):
    out = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    return out["messages"][-1].content


print("\nalice:", say(alice, "Remember that my favourite colour is green."))
print("bob:  ", say(bob, "What is my favourite colour?"))      # different thread: no memory
print("alice:", say(alice, "What is my favourite colour?"))    # same thread: remembers
# InMemorySaver forgets when the program stops. For real apps use a persistent
# checkpointer (SQLite / Postgres packages for LangGraph).
