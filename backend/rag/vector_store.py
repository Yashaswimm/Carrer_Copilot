from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
import logging

logger = logging.getLogger(__name__)

# Directory where your processed vector store will be saved
PERSIST_DIRECTORY = "./rag_data/chroma_db"
# Directory where your raw documents are stored
DOC_DATA_DIRECTORY = "./rag/data"

def get_embedding_model():
    """Initializes and returns the Google Generative AI Embeddings model."""
    try:
        # Ensure GEMINI_API_KEY is loaded via dotenv in main.py or wherever this is called
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found. Please set it in your .env file.")
        return GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    except Exception as e:
        logger.error(f"Error initializing Google Generative AI Embeddings: {e}")
        raise

def load_documents_from_directory(directory: str):
    """Loads documents from a specified directory."""
    documents = []
    for root, _, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                if file.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                elif file.endswith(".txt"):
                    loader = TextLoader(file_path)
                elif file.endswith(".docx"):
                    loader = Docx2txtLoader(file_path)
                else:
                    logger.warning(f"Skipping unsupported file type: {file_path}")
                    continue
                documents.extend(loader.load())
                logger.info(f"Loaded {len(documents)} documents from {file_path}")
            except Exception as e:
                logger.error(f"Error loading document {file_path}: {e}")
    return documents

def get_vector_store():
    """
    Initializes and returns the Chroma vector store.
    If the store doesn't exist, it loads documents, splits them, and creates it.
    """
    embeddings = get_embedding_model()
    
    if os.path.exists(PERSIST_DIRECTORY) and os.listdir(PERSIST_DIRECTORY):
        logger.info(f"Loading existing ChromaDB from {PERSIST_DIRECTORY}")
        vector_store = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    else:
        logger.info(f"No existing ChromaDB found. Creating a new one from {DOC_DATA_DIRECTORY}")
        all_documents = load_documents_from_directory(DOC_DATA_DIRECTORY)
        if not all_documents:
            logger.warning(f"No documents found in {DOC_DATA_DIRECTORY} to build the vector store.")
            # Create an empty vector store if no documents, or handle as an error
            # For now, let's allow it to proceed, but RAG queries will yield no results
            return Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(all_documents)
        logger.info(f"Split {len(all_documents)} documents into {len(chunks)} chunks.")

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding_function=embeddings,
            persist_directory=PERSIST_DIRECTORY
        )
        vector_store.persist()
        logger.info(f"ChromaDB created and persisted to {PERSIST_DIRECTORY}")
    
    return vector_store

# Example usage (for testing)
if __name__ == "__main__":
    load_dotenv() # Ensure env vars are loaded for testing
    # Create some dummy data for testing
    os.makedirs(os.path.join(DOC_DATA_DIRECTORY, "job_descriptions"), exist_ok=True)
    with open(os.path.join(DOC_DATA_DIRECTORY, "job_descriptions", "sample_jd.txt"), "w") as f:
        f.write("Software Engineer Job Description: Develop high-quality software solutions. Requirements: Python, AWS, Docker.")
    with open(os.path.join(DOC_DATA_DIRECTORY, "resume_examples", "senior_dev_resume_tips.txt"), "w") as f:
        f.write("For a Senior Developer Resume, focus on impact and leadership. Use strong action verbs.")

    # Get or create the vector store
    vector_store = get_vector_store()
    
    # Test retrieval
    query = "What are key skills for a software engineer?"
    retrieved_docs = vector_store.similarity_search(query, k=2)
    print(f"\nQuery: '{query}'")
    for i, doc in enumerate(retrieved_docs):
        print(f"Retrieved Document {i+1}:")
        print(doc.page_content)
        print("-" * 20)

    query = "How to write a senior developer resume?"
    retrieved_docs = vector_store.similarity_search(query, k=1)
    print(f"\nQuery: '{query}'")
    for i, doc in enumerate(retrieved_docs):
        print(f"Retrieved Document {i+1}:")
        print(doc.page_content)
        print("-" * 20)