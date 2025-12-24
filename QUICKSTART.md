# 🚀 Quick Start Guide

Get up and running in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Set Up Environment (Optional)

If you want to use OpenAI embeddings/LLM, create a `.env` file:

```env
OPENAI_API_KEY=your_api_key_here
```

**Note**: You can use the system with FREE local embeddings! Just skip this step and select "Local (Free)" in the UI.

## Step 3: Run the App

```bash
streamlit run app.py
```

## Step 4: Upload PDFs

1. Open the sidebar (click the arrow on the left)
2. Upload one or more PDF files
3. Click "Process & Index PDFs"
4. Wait for processing to complete

## Step 5: Start Chatting!

Type your question in the chat box and press Enter. The AI will:
- Search your documents semantically
- Generate an answer based on the relevant chunks
- Show you the source documents it used

## Example Questions

- "What is this document about?"
- "Summarize the main points"
- "What are the key findings?"
- "List the important dates mentioned"

## Troubleshooting

### "No module named 'langchain'"
→ Run `pip install -r requirements.txt` again

### "OPENAI_API_KEY not found"
→ Either create a `.env` file OR select "Local (Free)" embeddings in the sidebar

### PDFs not processing
→ Make sure PDFs are not password-protected and are valid files

### Slow responses
→ Reduce the number of chunks (k) in the sidebar settings

---

**That's it! You're ready to chat with your PDFs! 🎉**

