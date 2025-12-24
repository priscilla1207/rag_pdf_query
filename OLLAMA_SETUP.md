# 🦙 Using Ollama (Free Local LLM)

Ollama is a free, local LLM that runs on your computer. No API keys or costs!

## 🚀 Quick Setup (3 Steps)

### Step 1: Install Ollama
Download and install from: **https://ollama.ai**

### Step 2: Download a Model
Open your terminal and run:
```bash
ollama pull llama3
```

**Popular models:**
- `llama3` - Good balance (recommended)
- `llama3.2` - Smaller, faster
- `mistral` - Great quality
- `qwen2.5` - Excellent for Q&A
- `gemma2` - Google's model

### Step 3: Start Ollama
Ollama should start automatically, but if not:
```bash
ollama serve
```

Or just open the Ollama app.

## ✅ You're Ready!

Now in the Streamlit app:
1. Select **"Ollama (Free, Local)"** as your LLM Model
2. Choose the model you downloaded (e.g., `llama3`)
3. Upload PDFs and start chatting!

## 💡 Tips

- **First run is slower**: Models download on first use
- **More RAM = Better**: Larger models need more memory
- **Model sizes**: `llama3` ~4.7GB, `llama3.2` ~2GB, `mistral` ~4.1GB

## 🔧 Troubleshooting

**"Connection refused" error:**
- Make sure Ollama is running: `ollama serve`
- Check if Ollama is accessible: Open browser to http://localhost:11434

**"Model not found" error:**
- Pull the model first: `ollama pull <model_name>`
- List available models: `ollama list`

**Slow responses:**
- Use a smaller model like `llama3.2`
- Close other applications to free up RAM
- Use fewer chunks in search settings

---

**That's it! Enjoy free, local AI without API keys or costs! 🎉**

