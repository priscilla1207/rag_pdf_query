"""
Example usage script for the RAG system
This demonstrates how to use the system programmatically
"""

from ingest import PDFIngester
from rag_pipeline import RAGPipeline
import os

def main():
    """
    Example: Load PDFs and ask questions
    """
    
    # Step 1: Initialize PDF Ingester
    # Use local embeddings (free, no API key needed)
    print("Initializing PDF Ingester...")
    ingester = PDFIngester(use_openai=False)
    
    # Step 2: Ingest PDFs
    # Option A: Ingest a single PDF
    pdf_path = "data/pdfs/example.pdf"  # Replace with your PDF path
    
    if os.path.exists(pdf_path):
        print(f"Ingesting PDF: {pdf_path}")
        ingester.ingest_pdf(pdf_path)
    else:
        # Option B: Ingest all PDFs from a directory
        print("Ingesting all PDFs from data/pdfs/ directory...")
        ingester.ingest_directory("data/pdfs/")
    
    # Step 3: Get vectorstore
    vectorstore = ingester.get_vectorstore()
    
    if vectorstore is None:
        print("Error: No vectorstore created. Make sure PDFs exist in data/pdfs/")
        return
    
    # Step 4: Initialize RAG Pipeline
    # Note: This requires OpenAI API key
    print("\nInitializing RAG Pipeline...")
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not found in environment variables")
        print("Please set it in .env file or export it:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        return
    
    rag_pipeline = RAGPipeline(vectorstore, use_openai=True)
    
    # Step 5: Ask questions
    print("\n" + "="*50)
    print("Ready to answer questions!")
    print("="*50 + "\n")
    
    questions = [
        "What is the main topic of this document?",
        "Summarize the key points",
        "What are the important findings?",
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        print("-" * 50)
        
        result = rag_pipeline.query(question)
        print(f"Answer: {result['answer']}")
        
        print(f"\nSources ({len(result['source_documents'])} chunks):")
        for i, doc in enumerate(result['source_documents'][:2], 1):  # Show first 2 sources
            source_file = doc.metadata.get("source_file", "Unknown")
            page = doc.metadata.get("page", "Unknown")
            preview = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
            print(f"  {i}. {source_file} (Page {page})")
            print(f"     {preview}")
        
        print("\n" + "="*50)


if __name__ == "__main__":
    main()

