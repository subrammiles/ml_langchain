"""LangGraph: build LLM workflows as graphs of steps with shared state.

Chains run in a straight line. Real applications need branches, loops, and
retries. LangGraph models a workflow as:
  State: a typed dict that every step reads and updates
  Nodes: Python functions (often calling an LLM) that return state updates
  Edges: which node runs next; conditional edges choose based on the state
LangChain's create_agent is itself built on LangGraph.
"""
import os
from typing import Literal, TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

llm = init_chat_model(os.getenv("LLM_MODEL", "ollama:llama3.1:8b"), temperature=0)


# Example: a support-email workflow
#   classify -> (complaint) draft apology -> review -> (not ok) redraft, at most twice
#            -> (question)  draft answer   -> END
class State(TypedDict, total=False):
    email: str
    category: str
    draft: str
    feedback: str
    attempts: int


class Classification(BaseModel):
    category: Literal["complaint", "question"]


class Review(BaseModel):
    approved: bool
    feedback: str


def classify(state: State) -> State:
    result = llm.with_structured_output(Classification).invoke(
        f"Is this email a complaint or a question?\n\n{state['email']}")
    print(f"[classify] -> {result.category}")
    return {"category": result.category, "attempts": 0}


def answer_question(state: State) -> State:
    reply = llm.invoke(f"Write a short, helpful reply (max 3 sentences) to:\n\n{state['email']}")
    print("[answer_question] drafted a reply")
    return {"draft": reply.content}


def draft_apology(state: State) -> State:
    extra = f"\nImprove it using this feedback: {state['feedback']}" if state.get("feedback") else ""
    reply = llm.invoke("Write a short apology (max 3 sentences) to this customer and offer a "
                       f"concrete next step.{extra}\n\n{state['email']}")
    attempts = state.get("attempts", 0) + 1
    print(f"[draft_apology] attempt {attempts}")
    return {"draft": reply.content, "attempts": attempts}


def review(state: State) -> State:
    result = llm.with_structured_output(Review).invoke(
        "You review support replies. Approve only if the reply apologises AND offers a concrete "
        f"next step.\n\nReply:\n{state['draft']}")
    print(f"[review] approved={result.approved}")
    return {"feedback": "" if result.approved else result.feedback}


def route_by_category(state: State) -> str:
    return "draft_apology" if state["category"] == "complaint" else "answer_question"


def after_review(state: State) -> str:
    if not state["feedback"] or state["attempts"] >= 2:   # approved, or stop retrying
        return END
    return "draft_apology"                                 # loop back with feedback


graph = StateGraph(State)
graph.add_node("classify", classify)
graph.add_node("answer_question", answer_question)
graph.add_node("draft_apology", draft_apology)
graph.add_node("review", review)

graph.add_edge(START, "classify")
graph.add_conditional_edges("classify", route_by_category, ["draft_apology", "answer_question"])
graph.add_edge("answer_question", END)
graph.add_edge("draft_apology", "review")
graph.add_conditional_edges("review", after_review, ["draft_apology", END])

app = graph.compile()

# The graph structure as a Mermaid diagram (paste into mermaid.live to view)
print(app.get_graph().draw_mermaid())

for email in [
    "My order arrived two weeks late and the box was damaged. Very disappointed.",
    "Hi, do you ship to Singapore, and how long does it take?",
]:
    print(f"\nEMAIL: {email}")
    final = app.invoke({"email": email})
    print(f"FINAL REPLY ({final['category']}):\n{final['draft']}")

# Watch out: the "question" reply may invent facts (shipping times, prices),
# because the model has no real data. In a real system, add a node that looks
# the answer up first (a RAG retriever or a tool), as in RAGWithChroma/.
# Next steps in LangGraph: checkpointers for memory and pause/resume,
# human-in-the-loop approval (interrupt), and multi-agent graphs.
