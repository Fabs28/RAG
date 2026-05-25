from dotenv import load_dotenv
import os

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_postgres import PGVector

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to vector DB
vector_store = PGVector(
    embeddings=embeddings,
    collection_name="rag_collection",
    connection=DATABASE_URL
)

# Retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# User question
question = input("Ask a question: ")

# Retrieve relevant docs
docs = retriever.invoke(question)

context = "\n".join([doc.page_content for doc in docs])

# LLM
question = input("Ask a question: ")

docs = retriever.invoke(question)

print("\nRETRIEVED CONTEXT:\n")

for i, doc in enumerate(docs):
    print(f"Document {i+1}:")
    print(doc.page_content)
    print()