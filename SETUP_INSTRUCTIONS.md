# 🚀 Setup Instructions - Step by Step

## Step 1: Install Python Dependencies

Open your terminal in the project directory and run:

```bash
pip install -r requirements.txt
```

**Note**: If you encounter any errors, try:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Step 2: (Optional) Set Up OpenAI API Key

**Option A: Use FREE Local Embeddings (Recommended for first time)**
- Skip this step! The system works with free local embeddings
- Just select "Local (Free)" in the Streamlit UI sidebar

**Option B: Use OpenAI (Better quality, requires API key)**
1. Get an API key from: https://platform.openai.com/api-keys
2. Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```
   Or enter it directly in the Streamlit UI sidebar

---

## Step 3: Run the Application

```bash
streamlit run app.py
```

This will:
- Start a local web server
- Automatically open your browser
- Show the AI Document Chat interface

---

## Step 4: Upload and Process PDFs

1. **In the Sidebar:**
   - Click on "Upload PDFs" section
   - Select one or more PDF files from your computer
   - Click "🔄 Process & Index PDFs"
   - Wait for processing (may take 30 seconds to a few minutes)

2. **Alternative:** Place PDFs in `data/pdfs/` folder and click "Process & Index PDFs"

---

## Step 5: Start Chatting!

1. Type your question in the chat box at the bottom
2. Press Enter or click send
3. Wait for the AI to:
   - Search your documents semantically
   - Generate an answer based on relevant chunks
   - Show source documents used

---

## Example Questions to Try

- "What is this document about?"
- "Summarize the main points"
- "What are the key findings?"
- "List important dates mentioned"
- "Explain the methodology used"

---

## Troubleshooting

### Error: "No module named 'langchain'"
**Solution:** Run `pip install -r requirements.txt` again

### Error: "OPENAI_API_KEY not found"
**Solution:** Either:
- Use "Local (Free)" embeddings (no API key needed), OR
- Create `.env` file with your API key

### PDFs not processing
**Solution:** 
- Make sure PDFs are not password-protected
- Check that PDFs are valid files
- Try with a different PDF

### Slow responses
**Solution:**
- Reduce the number of chunks (k) in sidebar settings (try k=2 or k=3)
- Use GPT-3.5 instead of GPT-4

---

## Next Steps After Setup

1. ✅ Test with a sample PDF
2. ✅ Try different questions
3. ✅ Experiment with search settings (k value)
4. ✅ Upload multiple PDFs and ask cross-document questions
5. ✅ Check out `example_usage.py` for programmatic usage

---

**You're all set! Enjoy chatting with your PDFs! 🎉**

