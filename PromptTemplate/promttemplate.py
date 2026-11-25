from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

formatted_prompt = prompt.format(topic="deep learning")

print(formatted_prompt)

# format() returns a string; format_messages() returns chat messages for a model
print(prompt.format_messages(topic="deep learning"))
# See chat_prompts.py for system messages, history, and few-shot examples.
