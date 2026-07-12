# Document Q&A Assistant — Local RAG Chatbot

A Retrieval-Augmented Generation chatbot that lets you ask questions over your
own PDF/text documents. Built with LangChain, Google Gemini (embeddings +
chat), ChromaDB for local vector storage, and a Streamlit chat UI that shows
the retrieved source chunks behind every answer.

**Author:** Aarya Shirsath

---

## Features

- Ingests PDFs, `.txt`, and `.md` files from a `data/` folder
- Recursive chunking (1200 chars, 200 overlap) tuned to reduce broken context
- Rate-limit-aware ingestion: embeds in small batches with a delay between
  batches so free-tier Gemini API quotas aren't exceeded
- Chat UI shows **which document/page** each answer was grounded in, with a
  similarity/distance score — not just a black-box answer
- Persistent chat history within a session, with a one-click "Clear chat" reset
- Strict grounding: the model is instructed to say when the answer isn't in
  the retrieved context, instead of guessing

## Project Structure

```
rag-chatbot/
├── data/                 # Put your PDFs / text files here
├── ingest.py             # Loads, chunks, embeds, and stores documents
├── app.py                # Streamlit chat app
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key:

```
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

Get a key from [Google AI Studio](https://aistudio.google.com/apikey).

## Usage

**1. Add documents**

Drop PDFs or `.txt`/`.md` files into `data/`.

**2. Ingest them**

```bash
python ingest.py
```

This chunks each document, embeds the chunks with Gemini's
`text-embedding-004` model, and writes them to a local `chroma_store/`
directory. Progress is printed batch by batch.

**3. Launch the chat app**

```bash
streamlit run app.py
```

Open `http://localhost:8501` and start asking questions. Expand "Sources"
under any answer to see exactly which chunks it was grounded in.

## Notes

- Re-run `python ingest.py` any time you add new documents — it appends to
  the existing store.
- The `chroma_store/` and `data/` contents are gitignored since they're
  local artifacts and may contain private documents; only `data/.gitkeep`
  is tracked so the folder exists after cloning.
- If deploying to Streamlit Cloud, add `GEMINI_API_KEY` under App settings →
  Secrets rather than committing a `.env` file.
