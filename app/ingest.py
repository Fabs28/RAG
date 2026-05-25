from dotenv import load_dotenv
import os
import uuid

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_postgres import PGVector

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Load document
loader = TextLoader("app/documents/sample.txt")
documents = loader.load()

# Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Generate IDs manually
ids = [str(uuid.uuid4()) for _ in docs]

# Store vectors
vector_store = PGVector.from_documents(
    documents=docs,
    embedding=embeddings,
    ids=ids,
    collection_name="rag_collection",
    connection=DATABASE_URL,
)

print("Documents ingested successfully!")