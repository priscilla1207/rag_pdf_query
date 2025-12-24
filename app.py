"""
Streamlit App for AI Document Search & Chat with PDFs
Main UI for the RAG system
"""

import streamlit as st
import os
from pathlib import Path
import tempfile
from typing import List, Dict

from ingest import PDFIngester
from rag_pipeline import RAGPipeline

# Page configuration
st.set_page_config(
    page_title="AI Document Search & Chat",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: flex-start;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    </style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = None
    if "ingester" not in st.session_state:
        st.session_state.ingester = None
    if "pdfs_uploaded" not in st.session_state:
        st.session_state.pdfs_uploaded = False

def save_uploaded_file(uploaded_file) -> str:
    """Save uploaded file to temporary location"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        return tmp_file.name

def main():
    """Main application"""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">📚 AI Document Search & Chat</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Upload PDFs • Semantic Search • Chat with Documents</p>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Embedding choice
        use_openai_embeddings = st.radio(
            "Embedding Model",
            ["Local (Free)", "OpenAI (Requires API Key)"],
            help="Local uses Sentence Transformers (free). OpenAI requires API key but may be more accurate."
        )
        
        # LLM choice
        llm_option = st.radio(
            "LLM Model",
            ["Ollama (Free, Local)", "OpenAI GPT (Requires API Key)", "Mistral AI (Requires API Key)"],
            index=0,
            help="Choose your preferred language model"
        )
        
        llm_type = "ollama" if llm_option == "Ollama (Free, Local)" else "openai" if llm_option == "OpenAI GPT (Requires API Key)" else "mistral"
        llm_model_name = None
        
        if llm_option == "Ollama (Free, Local)":
            st.info("💡 **Ollama Setup:**\n1. Install Ollama from https://ollama.ai\n2. Run: `ollama pull llama3`\n3. Make sure Ollama is running")
            llm_model_name = st.selectbox(
                "Ollama Model",
                ["llama3", "llama3.2", "mistral", "qwen2.5", "gemma2"],
                index=0,
                help="Make sure you've pulled the model: ollama pull <model_name>"
            )
            ollama_base_url = st.text_input(
                "Ollama Base URL (optional)",
                value="http://localhost:11434",
                help="Default is http://localhost:11434"
            )
        elif llm_option == "OpenAI GPT (Requires API Key)":
            openai_api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                help="Get your API key from https://platform.openai.com/api-keys",
                value=st.session_state.get("openai_api_key", "")
            )
            if openai_api_key:
                os.environ["OPENAI_API_KEY"] = openai_api_key
                st.session_state.openai_api_key = openai_api_key
            
            llm_model_name = st.selectbox(
                "OpenAI Model",
                ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"],
                index=0,
                help="GPT-3.5 is cheaper and faster. GPT-4 is more accurate but expensive."
            )
        else:  # Mistral AI
            mistral_api_key = st.text_input(
                "Mistral API Key",
                type="password",
                help="Get your API key from https://console.mistral.ai/",
                value=st.session_state.get("mistral_api_key", "")
            )
            if mistral_api_key:
                os.environ["MISTRAL_API_KEY"] = mistral_api_key
                st.session_state.mistral_api_key = mistral_api_key
            
            llm_model_name = st.selectbox(
                "Mistral Model",
                ["mistral-tiny", "mistral-small", "mistral-medium"],
                index=0,
                help="Mistral models vary in size and capability"
            )
        
        st.divider()
        
        # Retrieval settings
        st.header("🔍 Search Settings")
        k_chunks = st.slider(
            "Number of chunks to retrieve",
            min_value=1,
            max_value=10,
            value=4,
            help="More chunks = more context but slower"
        )
        
        st.divider()
        
        # PDF Upload Section
        st.header("📄 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to search and chat with"
        )
        
        if st.button("🔄 Process & Index PDFs", type="primary"):
            if uploaded_files:
                with st.spinner("Processing PDFs... This may take a moment."):
                    try:
                        # Initialize ingester
                        ingester = PDFIngester(
                            use_openai=use_openai_embeddings
                        )
                        
                        # Save and process uploaded files
                        temp_paths = []
                        for uploaded_file in uploaded_files:
                            temp_path = save_uploaded_file(uploaded_file)
                            temp_paths.append(temp_path)
                            ingester.ingest_pdf(temp_path)
                        
                        # Clean up temp files
                        for temp_path in temp_paths:
                            if os.path.exists(temp_path):
                                os.unlink(temp_path)
                        
                        st.session_state.ingester = ingester
                        st.session_state.vectorstore = ingester.get_vectorstore()
                        
                        # Initialize RAG pipeline based on selected LLM
                        if llm_type == "ollama":
                            rag_pipeline = RAGPipeline(
                                st.session_state.vectorstore,
                                llm_type="ollama",
                                model_name=llm_model_name,
                                base_url=ollama_base_url if llm_option == "Ollama (Free, Local)" else "http://localhost:11434"
                            )
                        elif llm_type == "openai":
                            api_key = st.session_state.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
                            if not api_key:
                                st.error("Please provide OpenAI API key to use GPT")
                                raise ValueError("OpenAI API key required")
                            rag_pipeline = RAGPipeline(
                                st.session_state.vectorstore,
                                llm_type="openai",
                                model_name=llm_model_name,
                                openai_api_key=api_key
                            )
                        else:  # Mistral
                            api_key = st.session_state.get("mistral_api_key") or os.getenv("MISTRAL_API_KEY")
                            if not api_key:
                                st.error("Please provide Mistral API key")
                                raise ValueError("Mistral API key required")
                            rag_pipeline = RAGPipeline(
                                st.session_state.vectorstore,
                                llm_type="mistral",
                                model_name=llm_model_name,
                                mistral_api_key=api_key
                            )
                        
                        st.session_state.rag_pipeline = rag_pipeline
                        st.session_state.pdfs_uploaded = True
                        st.success(f"✅ Successfully processed {len(uploaded_files)} PDF(s)!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error processing PDFs: {str(e)}")
                        if llm_type == "ollama":
                            st.info("💡 Make sure Ollama is running: `ollama serve` or start the Ollama app")
            else:
                st.warning("Please upload at least one PDF file")
        
        # Load existing vectorstore
        if st.button("📂 Load Existing Index"):
            try:
                ingester = PDFIngester(
                    use_openai=use_openai_embeddings
                )
                vectorstore = ingester.load_vectorstore()
                
                st.session_state.ingester = ingester
                st.session_state.vectorstore = vectorstore
                
                # Initialize RAG pipeline with selected LLM
                if llm_type == "ollama":
                    rag_pipeline = RAGPipeline(
                        vectorstore,
                        llm_type="ollama",
                        model_name=llm_model_name,
                        base_url=ollama_base_url if llm_option == "Ollama (Free, Local)" else "http://localhost:11434"
                    )
                elif llm_type == "openai":
                    api_key = st.session_state.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
                    if not api_key:
                        st.error("Please provide OpenAI API key")
                        raise ValueError("OpenAI API key required")
                    rag_pipeline = RAGPipeline(
                        vectorstore,
                        llm_type="openai",
                        model_name=llm_model_name,
                        openai_api_key=api_key
                    )
                else:  # Mistral
                    api_key = st.session_state.get("mistral_api_key") or os.getenv("MISTRAL_API_KEY")
                    if not api_key:
                        st.error("Please provide Mistral API key")
                        raise ValueError("Mistral API key required")
                    rag_pipeline = RAGPipeline(
                        vectorstore,
                        llm_type="mistral",
                        model_name=llm_model_name,
                        mistral_api_key=api_key
                    )
                
                st.session_state.rag_pipeline = rag_pipeline
                st.session_state.pdfs_uploaded = True
                st.success("✅ Loaded existing index!")
                st.rerun()
                    
            except Exception as e:
                st.error(f"Error loading index: {str(e)}")
                if llm_type == "ollama":
                    st.info("💡 Make sure Ollama is running: `ollama serve` or start the Ollama app")
    
    # Main content area
    if not st.session_state.pdfs_uploaded:
        # Welcome screen
        st.info("👋 Welcome! Please upload PDFs in the sidebar to get started.")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            ### 🔍 Semantic Search
            Find information using meaning, not just keywords
            """)
        with col2:
            st.markdown("""
            ### 💬 Chat with PDFs
            Ask questions and get answers from your documents
            """)
        with col3:
            st.markdown("""
            ### 📄 Source References
            See exactly where answers come from
            """)
        
        st.markdown("---")
        st.markdown("""
        ### 🚀 How to Use
        
        1. **Upload PDFs**: Use the sidebar to upload one or more PDF files
        2. **Process**: Click "Process & Index PDFs" to create the search index
        3. **Ask Questions**: Type your question in the chat interface below
        4. **Get Answers**: Receive context-aware answers with source references
        
        ### 💡 Example Questions
        
        - "What are the main topics covered in this document?"
        - "Summarize the key findings"
        - "What methodology was used?"
        - "List all the important dates mentioned"
        """)
    
    else:
        # Chat interface
        st.header("💬 Chat with Your Documents")
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show source documents for assistant messages
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("📄 View Sources"):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"**Source {i}:** {source['source']} (Page {source['page']})")
                            st.markdown(f"*{source['content']}*")
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message to chat
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Get response from RAG pipeline
            with st.chat_message("assistant"):
                with st.spinner("Searching documents and generating answer..."):
                    try:
                        # Update retrieval k if changed
                        if st.session_state.rag_pipeline:
                            st.session_state.rag_pipeline.update_retrieval_k(k_chunks)
                        
                        # Query RAG pipeline
                        result = st.session_state.rag_pipeline.query(prompt)
                        answer = result["answer"]
                        source_docs = result["source_documents"]
                        
                        # Display answer
                        st.markdown(answer)
                        
                        # Format source documents
                        sources = []
                        for doc in source_docs:
                            sources.append({
                                "source": doc.metadata.get("source_file", "Unknown"),
                                "page": doc.metadata.get("page", "Unknown"),
                                "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content
                            })
                        
                        # Show sources
                        with st.expander("📄 View Sources"):
                            if sources:
                                for i, source in enumerate(sources, 1):
                                    st.markdown(f"**Source {i}:** {source['source']} (Page {source['page']})")
                                    st.markdown(f"*{source['content']}*")
                            else:
                                st.info("No sources available")
                        
                        # Add assistant message to chat
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })
                        
                    except Exception as e:
                        error_msg = f"Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": error_msg
                        })
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

if __name__ == "__main__":
    main()