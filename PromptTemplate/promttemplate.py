from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

formatted_prompt = prompt.format(topic="deep learning")

print(formatted_prompt)
