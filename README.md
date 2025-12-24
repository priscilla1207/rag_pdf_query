# 📚 AI Document Search & Chat with PDFs

A powerful RAG (Retrieval-Augmented Generation) system that allows you to upload PDF documents, search them using semantic search, and chat with them using LLMs. This project demonstrates a production-ready implementation of RAG architecture.

## ✨ Features

- 🔍 **Semantic Search**: Find information using meaning, not just keywords
- 💬 **Chat Interface**: Ask questions and get context-aware answers from your PDFs
- 📄 **Source References**: See exactly where answers come from with page numbers
- 🔄 **Multiple PDF Support**: Upload and index multiple PDF documents
- 🎯 **Accurate Answers**: Answers are grounded in your documents (no hallucination)
- 🚀 **Easy-to-Use UI**: Beautiful Streamlit interface for seamless interaction

## 🏗️ Architecture

```
PDFs → Text Extraction → Chunking → Embeddings → Vector Database → Retriever → LLM → Answer
```

### Core Components

1. **PDF Ingestion** (`ingest.py`): Loads PDFs, extracts text, chunks documents, and creates embeddings
2. **RAG Pipeline** (`rag_pipeline.py`): Performs semantic search and generates answers using LLM
3. **Streamlit UI** (`app.py`): User interface for uploading PDFs and chatting

## 🛠️ Tech Stack

- **LangChain**: RAG pipeline orchestration
- **ChromaDB**: Vector database for semantic search
- **Sentence Transformers / OpenAI Embeddings**: Text embeddings
- **OpenAI GPT**: LLM for answer generation
- **Streamlit**: Web UI
- **PyPDF**: PDF text extraction

## 📦 Installation

### 1. Clone or Download the Project

```bash
cd RAG
```

### 2. Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables (Optional)

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

**Note**: You can use local embeddings (free) without an API key, but you'll need an OpenAI API key for the LLM.

## 🚀 Usage

### Option 1: Streamlit Web App (Recommended)

```bash
streamlit run app.py
```

This will open a web interface in your browser where you can:
1. Upload PDF files in the sidebar
2. Click "Process & Index PDFs"
3. Ask questions in the chat interface

### Option 2: Programmatic Usage

```python
from ingest import PDFIngester
from rag_pipeline import RAGPipeline

# Initialize ingester (use local embeddings - free)
ingester = PDFIngester(use_openai=False)

# Ingest PDFs
ingester.ingest_pdf("data/pdfs/your_document.pdf")

# Get vectorstore
vectorstore = ingester.get_vectorstore()

# Initialize RAG pipeline (requires OpenAI API key)
rag_pipeline = RAGPipeline(vectorstore, use_openai=True)

# Ask questions
result = rag_pipeline.query("What is the main topic of this document?")
print(result["answer"])
print(result["source_documents"])
```

## 📁 Project Structure

```
ai-document-chat/
│
├── app.py               # Streamlit web application
├── ingest.py            # PDF loading and indexing
├── rag_pipeline.py      # RAG pipeline (retriever + LLM)
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── .env                 # Environment variables (create this)
└── data/
    └── pdfs/            # Place your PDF files here (optional)
```

## 🎯 How It Works

### 1. PDF Processing
- PDFs are loaded and text is extracted
- Text is split into chunks (1000 characters with 200 overlap)
- Each chunk is converted to embeddings (vectors)

### 2. Vector Storage
- Embeddings are stored in ChromaDB (vector database)
- This enables fast similarity search

### 3. Query Processing
- User asks a question
- Question is converted to embedding
- Most similar document chunks are retrieved (semantic search)
- Retrieved chunks are used as context for LLM
- LLM generates answer based on context

### 4. Response
- Answer is displayed to user
- Source documents are shown with page numbers

## 🔧 Configuration Options

### Embedding Models

- **Local (Free)**: Uses `sentence-transformers/all-MiniLM-L6-v2` - No API key needed
- **OpenAI**: Uses OpenAI embeddings - Requires API key, may be more accurate

### LLM Models

- **OpenAI GPT**: Uses GPT-3.5-turbo or GPT-4 - Requires API key

### Search Settings

- **Number of chunks (k)**: How many document chunks to retrieve (default: 4)
  - More chunks = more context but slower
  - Fewer chunks = faster but may miss information

## 📝 Example Questions

- "What are the main topics covered in this document?"
- "Summarize the key findings"
- "What methodology was used in this research?"
- "List all the important dates mentioned"
- "What are the eligibility criteria?"
- "Explain the conclusion"

## 🎓 Key Concepts You'll Learn

- **Embeddings**: Converting text to numerical vectors
- **Chunking**: Breaking documents into smaller pieces for better retrieval
- **Vector Similarity Search**: Finding similar content using cosine distance
- **RAG Architecture**: Combining retrieval with generation
- **Prompt Engineering**: Crafting prompts for better LLM responses

## 🐛 Troubleshooting

### Issue: "OPENAI_API_KEY not found"
- **Solution**: Create a `.env` file with your API key or set it in the Streamlit UI sidebar

### Issue: PDFs not processing
- **Solution**: Ensure PDFs are not password-protected and are valid PDF files

### Issue: Slow responses
- **Solution**: Reduce the number of chunks (k) in search settings or use GPT-3.5 instead of GPT-4

### Issue: ChromaDB errors
- **Solution**: Delete the `chroma_db` folder and re-index your documents

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 📧 Support

For questions or issues, please open an issue on the repository.

---

**Built with ❤️ using LangChain, ChromaDB, and Streamlit**

