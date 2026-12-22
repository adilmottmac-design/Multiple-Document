# AI Document Assistant

Ask questions about PDF, DOCX, TXT and MD files, from your computer or Google Drive.

## Run it (Python 3.10 to 3.12 recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (add it to `.gitignore`):

```toml
GROQ_API_KEY = "your-key-from-console.groq.com"
# GROQ_MODEL = "openai/gpt-oss-120b"   # optional, default is openai/gpt-oss-20b
```

```bash
streamlit run app.py
```

On Streamlit Community Cloud, paste the same lines into the app's **Secrets** setting.

## How it works

1. **Extract**: one function per file type. PDFs keep page numbers.
2. **Chunk**: 800 characters with 150 overlap, keeping filename and page.
3. **Embed**: `all-MiniLM-L6-v2`, stored in a FAISS index.
4. **Search**: 70% semantic score + 30% keyword score, top 5 chunks.
5. **Answer**: Groq answers only from those chunks, and the sources are shown.

Each file is embedded once (`st.cache_data`); the index lives in `st.session_state`.
Click **Process documents** again after changing files.

## Limits

- Drive items must be shared as "Anyone with the link".
- Scanned PDFs need OCR, which is not included.
- DOCX, TXT and MD have no page numbers.
- The embedding model works best with English and downloads on first run.
- Retrieved text is sent to Groq, so check that this is acceptable for private files.
