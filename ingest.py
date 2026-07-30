"""
ingest.py
Reads documents from data/, splits them into chunks, embeds them with
Google Gemini, and persists the vectors in a local ChromaDB store.

Author: Aarya Shirsath
"""

import os
import sys
import time
import glob

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_DIR = "data"
PERSIST_DIR = "chroma_store"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 20   # keep small to stay under free-tier rate limits
BATCH_SLEEP_SECONDS = 2


def load_documents():
    docs = []
    paths = glob.glob(os.path.join(DATA_DIR, "**", "*"), recursive=True)

    for path in paths:
        if os.path.isdir(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(path)
            elif ext in (".txt", ".md"):
                loader = TextLoader(path, encoding="utf-8")
            else:
                print(f"  Skipping unsupported file type: {path}")
                continue
            loaded = loader.load()
            docs.extend(loaded)
            print(f"  Loaded {len(loaded)} page(s)/doc(s) from {path}")
        except Exception as e:
            print(f"  Failed to load {path}: {e}")

    return docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def embed_and_store(chunks):
    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY not set. Add it to a .env file.")
        sys.exit(1)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GEMINI_API_KEY"],
    )

    vectordb = Chroma(
        collection_name="knowledge_base",
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

    total = len(chunks)
    for i in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[i:i + EMBED_BATCH_SIZE]
        vectordb.add_documents(batch)
        done = min(i + EMBED_BATCH_SIZE, total)
        print(f"  Embedded {done}/{total} chunks")
        if done < total:
            time.sleep(BATCH_SLEEP_SECONDS)  # throttle to respect rate limits

    print(f"Vector store persisted to '{PERSIST_DIR}/'")


def main():
    print("Loading documents from data/ ...")
    docs = load_documents()
    if not docs:
        print("No documents found in data/. Add PDFs or .txt/.md files and re-run.")
        return

    chunks = chunk_documents(docs)
    print("Embedding chunks and writing to ChromaDB (this may take a while)...")
    embed_and_store(chunks)
    print("Ingestion complete.")


if __name__ == "__main__":
    main()
