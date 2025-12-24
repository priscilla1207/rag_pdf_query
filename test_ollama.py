"""
Quick test script to verify Ollama setup
Run this to check if Ollama is working correctly
"""

import sys
from rag_pipeline import RAGPipeline, OLLAMA_AVAILABLE

print("🔍 Testing Ollama Setup...")
print("=" * 50)

# Check if Ollama library is installed
if not OLLAMA_AVAILABLE:
    print("❌ ERROR: langchain-ollama is not installed")
    print("   Install it with: pip install langchain-ollama")
    sys.exit(1)

print("✅ langchain-ollama is installed")

# Try to import ChatOllama
try:
    from langchain_ollama import ChatOllama
    print("✅ ChatOllama imported successfully")
except Exception as e:
    print(f"❌ ERROR importing ChatOllama: {e}")
    sys.exit(1)

# Test connection to Ollama
try:
    print("\n🔌 Testing connection to Ollama server...")
    llm = ChatOllama(model="llama3", base_url="http://localhost:11434")
    print("✅ Connected to Ollama server")
    
    # Try a simple test query
    print("\n🧪 Testing llama3 with a simple query...")
    response = llm.invoke("Say 'Hello' in one word.")
    print(f"✅ Response received: {response.content[:50]}...")
    print("\n🎉 Everything is working! You can use llama3 in the app.")
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    print("\n💡 Troubleshooting:")
    print("   1. Make sure Ollama is installed: https://ollama.ai")
    print("   2. Make sure Ollama is running: ollama serve")
    print("   3. Download llama3: ollama pull llama3")
    print("   4. Check if Ollama is accessible: http://localhost:11434")
    sys.exit(1)

