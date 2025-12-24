"""
Test script for LLaMA RAG pipeline
"""
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from rag_pipeline import RAGPipeline

# Load environment variables
load_dotenv()

def setup_test_rag():
    """Set up a test RAG pipeline with LLaMA"""
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": "cpu"},  # Use "cuda" if you have a GPU
        encode_kwargs={"normalize_embeddings": False}
    )
    
    # Create a simple vector store with test data
    test_docs = [
        "The capital of France is Paris.",
        "The Eiffel Tower is located in Paris.",
        "France is known for its wine and cheese.",
        "The official language of France is French."
    ]
    
    # Create FAISS index
    vectorstore = FAISS.from_texts(test_docs, embeddings)
    
    # Initialize RAG pipeline with LLaMA
    rag = RAGPipeline(
        vectorstore=vectorstore,
        llm_type="ollama",
        model_name="llama2"  # or any other model you have pulled with Ollama
    )
    
    return rag

def test_rag_query():
    """Test the RAG pipeline with a query"""
    print("Setting up RAG pipeline with LLaMA...")
    rag = setup_test_rag()
    
    # Test query
    query = "What is the capital of France?"
    print(f"\nQuestion: {query}")
    
    # Get answer
    result = rag.query(query)
    print("\nAnswer:", result["answer"])
    print("\nSource documents:")
    for i, doc in enumerate(result["source_documents"], 1):
        print(f"{i}. {doc.page_content[:100]}...")

if __name__ == "__main__":
    print("LLaMA RAG Test")
    print("==============")
    print("Note: Make sure Ollama is running and you have pulled the LLaMA model")
    print("Run 'ollama serve' in a separate terminal if you haven't already")
    print("Run 'ollama pull llama2' to download the model if needed\n")
    
    test_rag_query()
