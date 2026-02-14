from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

# Step 1: Split text
text = "Machine learning allows systems to learn from data. Deep learning uses neural networks."

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

docs = splitter.create_documents([text])

# Step 2: Create vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    docs,
    embedding=embeddings
)

# Step 3: Create retriever
retriever = vectorstore.as_retriever()

# Step 4: Create QA chain
qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4o-mini"),
    retriever=retriever
)

# Step 5: Ask question
result = qa.invoke("What is deep learning?")

print(result)
