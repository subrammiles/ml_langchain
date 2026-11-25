"""Structured output: get typed Python objects from an LLM instead of free text.

Describe the shape you want with a Pydantic model. with_structured_output()
makes the model fill it in and validates the result, so your code can use
fields directly (no fragile string parsing).
"""
import os
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

llm = init_chat_model(os.getenv("LLM_MODEL", "ollama:llama3.1:8b"), temperature=0)


# 1) Extract fields from unstructured text
class JobPosting(BaseModel):
    """Details extracted from a job advertisement."""
    title: str = Field(description="Job title")
    company: str
    location: str
    remote: bool = Field(description="True if remote work is allowed")
    min_years_experience: int | None = Field(default=None, description="Minimum years of experience")
    skills: list[str] = Field(description="Required technical skills")


extractor = llm.with_structured_output(JobPosting)
ad = ("Acme Analytics is hiring a Senior Data Engineer in Pune. Hybrid work is possible "
      "(2 days remote a week). You need 5+ years of experience with Python, Spark and Airflow; "
      "AWS knowledge is a plus.")
job = extractor.invoke(ad)
print("Type:", type(job).__name__)
print(job.model_dump_json(indent=2))
print("Use fields directly:", job.title, "|", ", ".join(job.skills))

# 2) Classification with a fixed set of labels (Literal restricts the choices)
class TicketTriage(BaseModel):
    category: Literal["billing", "technical", "account", "other"]
    urgency: Literal["low", "medium", "high"]
    summary: str = Field(description="One short sentence")


triage = (
    ChatPromptTemplate.from_messages([
        ("system", "Triage customer support tickets."),
        ("human", "{ticket}"),
    ])
    | llm.with_structured_output(TicketTriage)
)
tickets = [
    "I was charged twice for my subscription this month, please refund one payment.",
    "The app crashes every time I upload a photo. I have a deadline in an hour!",
    "How do I change the email address on my account?",
]
print()
for t, r in zip(tickets, triage.batch([{"ticket": t} for t in tickets])):
    print(f"{r.category:<10} {r.urgency:<7} {r.summary}")

# 3) Lists of objects: wrap them in a container model
class Person(BaseModel):
    name: str
    role: str


class People(BaseModel):
    people: list[Person]


text = "At the launch, CEO Maria Lopez spoke first, then CTO Ken Ito demoed the product."
for p in llm.with_structured_output(People).invoke(text).people:
    print(f"\n{p.name}: {p.role}", end="")
print()

# Pydantic validates types: a wrong type raises an error instead of silently
# passing bad data on. Small local models occasionally fail to follow a schema;
# keep schemas simple, use clear field descriptions, and handle errors.
