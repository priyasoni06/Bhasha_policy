import os
import shutil
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb
from langchain_cohere import CohereEmbeddings

# Define where the database will live on your server
DB_PATH = "vectorstore/insurance_db"

def get_embedding_model():
    """Initializes and returns the Cohere cloud embedding model."""
    print("Loading Cohere Cloud Embeddings (Zero RAM footprint!)...")
    return CohereEmbeddings(
        model="embed-english-light-v3.0",
        cohere_api_key=os.environ.get("COHERE_API_KEY")
    )


def create_vector_db(clean_chunks):
    """
    Takes clean text chunks, generates embeddings, and stores them in ChromaDB.
    Clears old collections via ChromaDB's API instead of deleting the folder on disk
    to prevent SQLite 'code: 1032 attempt to write a readonly database' errors.
    """
    print("Step 3: Preparing Vector Database...")
    # Ensure the directory structure exists

    os.makedirs(DB_PATH, exist_ok=True)

    # 1. Connect to PersistentClient and clear existing collections safely
    client = chromadb.PersistentClient(path=DB_PATH)
    for col in client.list_collections():
        col_name = col.name if hasattr(col, "name") else col
        client.delete_collection(name=col_name)

    # 2. Load the embedding model
    embeddings = get_embedding_model()

    # 3. Create the Vectorstore using the same active client
    print("Step 4: Creating new ChromaDB and generating embeddings...")
    vectorstore = Chroma.from_documents(
        documents=clean_chunks,
        embedding=embeddings,
        client=client
    )

    print("✅ Vector DB Created Successfully!")
    return vectorstore