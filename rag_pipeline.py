import os
from typing import List, Dict, Any
from pathlib import Path
import PyPDF2
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class PDFProcessor:
    """Handles PDF text extraction and processing"""
    
    @staticmethod
    def extract_text_from_pdf(pdf_path: str) -> str:
        """Extract text from a PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            print(f"Error reading {pdf_path}: {str(e)}")
            return ""

class SimpleRAG:
    """Simple RAG system using sentence-transformers"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"Loading model '{model_name}'...")
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
        self.sources = []
    
    def load_documents(self, pdf_paths: List[str]) -> bool:
        """Load and process PDF documents"""
        self.documents = []
        self.sources = []
        
        for pdf_path in pdf_paths:
            print(f"Processing {os.path.basename(pdf_path)}...")
            text = PDFProcessor.extract_text_from_pdf(pdf_path)
            if not text.strip():
                print(f"Warning: No text extracted from {pdf_path}")
                continue
            
            # Split text into chunks (simple splitting by sentences)
            chunks = [chunk.strip() for chunk in text.split('.') if chunk.strip()]
            if not chunks:
                print(f"Warning: No valid text chunks found in {pdf_path}")
                continue
                
            self.documents.extend(chunks)
            self.sources.extend([pdf_path] * len(chunks))
        
        if not self.documents:
            print("Error: No valid text was extracted from the provided PDFs.")
            return False
        
        # Generate embeddings for all documents
        print("\nGenerating embeddings... (this may take a while)")
        try:
            self.embeddings = self.model.encode(self.documents)
            print(f"Successfully processed {len(self.documents)} text chunks.")
            return True
        except Exception as e:
            print(f"Error generating embeddings: {str(e)}")
            return False
    
    def query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """Query the RAG system"""
        if self.embeddings is None or len(self.embeddings) == 0:
            return {"answer": "No documents loaded or no valid text was extracted.", "sources": []}
        
        try:
            # Get query embedding
            query_embedding = self.model.encode([question])
            
            # Calculate similarity
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            
            # Get top k most similar documents
            top_indices = similarities.argsort()[-top_k:][::-1]
            
            # Get context from top documents
            context = "\n".join([f"- {self.documents[i]}" for i in top_indices])
            
            # Format the answer
            answer = (
                f"Question: {question}\n\n"
                f"Based on the following context:\n{context}\n\n"
                "Note: This is a basic RAG system. For more accurate answers, "
                "consider integrating with an LLM for answer generation."
            )
            
            return {
                "answer": answer,
                "sources": [{
                    "content": self.documents[i],
                    "source": str(self.sources[i]),
                    "similarity": f"{similarities[i]:.2f}"
                } for i in top_indices]
            }
        except Exception as e:
            return {"answer": f"Error processing your query: {str(e)}", "sources": []}

def get_pdf_files(path: str) -> List[str]:
    """Get list of PDF files from a path (file or directory)"""
    path = Path(path)
    
    if not path.exists():
        print(f"Error: The path '{path}' does not exist.")
        return []
    
    if path.is_file() and path.suffix.lower() == '.pdf':
        return [str(path)]
    elif path.is_dir():
        pdf_files = list(path.glob("*.pdf"))
        return [str(p) for p in pdf_files]
    else:
        print(f"Error: '{path}' is not a valid PDF file or directory.")
        return []

def main():
    print("=" * 60)
    print("Simple RAG System - Document Question Answering")
    print("=" * 60)
    
    # Initialize RAG system
    print("\nInitializing RAG system...")
    rag = SimpleRAG()
    
    # Get PDF files from user
    print("\n" + "-" * 60)
    print("Document Loading")
    print("-" * 60)
    while True:
        pdf_path = input("\nEnter the path to a PDF file or directory containing PDFs: ").strip()
        if not pdf_path:
            pdf_path = "."
        
        pdf_files = get_pdf_files(pdf_path)
        
        if not pdf_files:
            print("No PDF files found. Please try again.")
            continue
        
        print(f"\nFound {len(pdf_files)} PDF file(s):")
        for i, pdf in enumerate(pdf_files, 1):
            print(f"{i}. {os.path.basename(pdf)}")
        
        confirm = input("\nIs this correct? (y/n): ").strip().lower()
        if confirm == 'y':
            break
    
    # Load documents
    print("\n" + "-" * 60)
    print("Processing Documents")
    print("-" * 60)
    if not rag.load_documents(pdf_files):
        print("Failed to process documents. Exiting...")
        return
    
    # Interactive query loop
    print("\n" + "=" * 60)
    print("Query the RAG System")
    print("=" * 60)
    print("\nType 'quit' to exit.\n")
    
    while True:
        question = input("Your question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        print("\n" + "=" * 80)
        print("Processing your question...\n")
        
        result = rag.query(question)
        
        print("\n" + "=" * 80)
        print("Answer:")
        print("-" * 80)
        print(result["answer"])
        
        if result["sources"]:
            print("\n" + "=" * 80)
            print("Sources (most relevant first):")
            print("-" * 80)
            for i, source in enumerate(result["sources"], 1):
                print(f"\nSource {i} (Similarity: {source['similarity']}):")
                print(f"From: {os.path.basename(source['source'])}")
                print("\nContent:")
                content = source['content']
                print(content[:500] + "..." if len(content) > 500 else content)
        
        print("\n" + "=" * 80 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")