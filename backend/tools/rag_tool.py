from crewai.tools import BaseTool
from rag.vector_store import get_vector_store
import logging

logger = logging.getLogger(__name__)

class RAGTool(BaseTool):
    name: str = "RAG Information Retrieval Tool"
    description: str = "Retrieves relevant information from the knowledge base using RAG for context, best practices, market trends, etc."

    def _run(self, query: str) -> str:
        """
        Searches the vector store for documents relevant to the query.
        """
        try:
            vector_store = get_vector_store()
            retrieved_docs = vector_store.similarity_search(query, k=3) # Retrieve top 3 relevant documents
            
            if not retrieved_docs:
                logger.info(f"No documents found for RAG query: {query}")
                return "No relevant information found in the knowledge base."
            
            # Concatenate content from retrieved documents
            context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
            logger.info(f"RAG retrieved context for query: {query[:50]}...")
            return context
        except Exception as e:
            logger.error(f"Error during RAG retrieval for query '{query}': {e}")
            return f"Error retrieving information from knowledge base: {e}"