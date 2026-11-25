"""Retrieval-augmented generation (RAG) with Chroma, written with LCEL.

Load -> split into chunks -> embed -> store in Chroma -> retrieve the chunks
most similar to the question -> give them to the LLM as context.

(Older tutorials use RetrievalQA from langchain.chains; it was removed in
LangChain 1.0. The chain below does the same thing and is easy to customise.)
"""
import os

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm = init_chat_model(os.getenv("LLM_MODEL", "ollama:llama3.1:8b"), temperature=0)
# Embeddings: "ollama:nomic-embed-text" (local) or "openai:text-embedding-3-small"
embeddings = init_embeddings(os.getenv("EMBED_MODEL", "ollama:nomic-embed-text"))

# Step 1: Documents (with metadata so answers can cite their source)
documents = [
    Document("Machine learning allows systems to learn patterns from data instead of "
             "following hand-written rules. Common types are supervised, unsupervised "
             "and reinforcement learning.", metadata={"source": "ml_basics.txt"}),
    Document("Deep learning uses neural networks with many layers. It works especially "
             "well for images, audio and text, but needs a lot of data and compute.",
             metadata={"source": "deep_learning.txt"}),
    Document("Overfitting happens when a model memorises the training data and performs "
             "badly on new data. Regularization, more data and early stopping help.",
             metadata={"source": "overfitting.txt"}),
]

# Step 2: Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents(documents)
print(f"{len(documents)} documents -> {len(chunks)} chunks")

# Step 3: Embed and store (in memory; pass persist_directory="chroma_db" to keep it)
vectorstore = Chroma.from_documents(chunks, embedding=embeddings, collection_name="ml_notes")

# Step 4: Retriever: returns the k most similar chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Step 5: The RAG chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using ONLY the context below. If the answer is not in the context, "
               "say you don't know.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def format_docs(docs):
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

for question in ["What is deep learning?", "How can I prevent overfitting?",
                 "Who won the 2018 football world cup?"]:
    sources = [d.metadata["source"] for d in retriever.invoke(question)]
    print(f"\nQ: {question}\nA: {rag_chain.invoke(question)}\nRetrieved: {sources}")
# The last question is not covered by the documents: a good RAG prompt makes
# the model say so instead of answering from memory.
