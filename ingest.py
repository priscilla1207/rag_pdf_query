"""
PDF Ingestion Module
Handles PDF loading, text extraction, chunking, and vector database indexing
"""

import os
from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()


class PDFIngester:
    """
    Handles PDF ingestion: loading, chunking, and indexing into vector database
    """
    
    def __init__(self, use_openai: bool = False, persist_directory: str = "./faiss_index"):
        """
        Initialize the PDF ingester
        
        Args:
            use_openai: If True, use OpenAI embeddings (requires API key)
                       If False, use local Sentence Transformers (free)
            persist_directory: Directory to persist the vector database
        """
        self.persist_directory = persist_directory
        self.use_openai = use_openai
        
        # Initialize embeddings
        if use_openai:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        else:
            # Use local embeddings (no API key needed)
            model_name = "sentence-transformers/all-MiniLM-L6-v2"
            self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        
        # Text splitter for chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # Initialize or load vector store
        self.vectorstore = None
        
    def load_pdf(self, pdf_path: str) -> List:
        """
        Load and extract text from a PDF file
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of Document objects with extracted text
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        print(f"Loading PDF: {pdf_path}")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # Add metadata about source file
        for doc in documents:
            doc.metadata['source_file'] = os.path.basename(pdf_path)
        
        return documents
    
    def chunk_documents(self, documents: List) -> List:
        """
        Split documents into smaller chunks for better retrieval
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        print(f"Chunking {len(documents)} documents...")
        chunks = self.text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks")
        return chunks
    
    def create_vectorstore(self, documents: List, collection_name: str = "pdf_documents"):
        """
        Create or update vector store with documents
        
        Args:
            documents: List of Document objects (should be chunked)
            collection_name: Name of the collection (not used for FAISS, kept for compatibility)
        """
        if self.vectorstore is None:
            print(f"Creating new vector store")
            self.vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
        else:
            print(f"Adding documents to existing vector store...")
            self.vectorstore.add_documents(documents)
        
        print(f"Vector store created/updated with {len(documents)} chunks")
    
    def load_vectorstore(self, collection_name: str = "pdf_documents"):
        """
        Load existing vector store from disk
        
        Args:
            collection_name: Name of the collection (not used for FAISS, kept for compatibility)
        """
        index_path = os.path.join(self.persist_directory, "index.faiss")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        
        print(f"Loading existing vector store from {self.persist_directory}")
        self.vectorstore = FAISS.load_local(
            self.persist_directory,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        return self.vectorstore
    
    def ingest_pdf(self, pdf_path: str, collection_name: str = "pdf_documents"):
        """
        Complete ingestion pipeline: load PDF, chunk, and index
        
        Args:
            pdf_path: Path to the PDF file
            collection_name: Name of the collection (not used for FAISS, kept for compatibility)
            
        Returns:
            Vector store instance
        """
        # Load PDF
        documents = self.load_pdf(pdf_path)
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Create or update vector store
        if self.vectorstore is None:
            self.create_vectorstore(chunks, collection_name)
            # Save to disk
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vectorstore.save_local(self.persist_directory)
        else:
            self.vectorstore.add_documents(chunks)
            self.vectorstore.save_local(self.persist_directory)
        
        return self.vectorstore
    
    def ingest_directory(self, directory_path: str, collection_name: str = "pdf_documents"):
        """
        Ingest all PDFs from a directory
        
        Args:
            directory_path: Path to directory containing PDFs
            collection_name: Name of the collection (not used for FAISS, kept for compatibility)
            
        Returns:
            Vector store instance
        """
        pdf_files = list(Path(directory_path).glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {directory_path}")
            return None
        
        print(f"Found {len(pdf_files)} PDF files")
        
        all_chunks = []
        for pdf_path in pdf_files:
            try:
                documents = self.load_pdf(str(pdf_path))
                chunks = self.chunk_documents(documents)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"Error processing {pdf_path}: {e}")
                continue
        
        if all_chunks:
            if self.vectorstore is None:
                self.create_vectorstore(all_chunks, collection_name)
                # Save to disk
                os.makedirs(self.persist_directory, exist_ok=True)
                self.vectorstore.save_local(self.persist_directory)
            else:
                self.vectorstore.add_documents(all_chunks)
                self.vectorstore.save_local(self.persist_directory)
        
        return self.vectorstore
    
    def get_vectorstore(self):
        """Get the current vector store instance"""
        return self.vectorstore


if __name__ == "__main__":
    # Example usage
    ingester = PDFIngester(use_openai=False)  # Use local embeddings
    
    # Ingest a single PDF
    # ingester.ingest_pdf("data/pdfs/example.pdf")
    
    # Or ingest all PDFs from directory
    # ingester.ingest_directory("data/pdfs/")
    
    print("PDF ingestion module ready!")

