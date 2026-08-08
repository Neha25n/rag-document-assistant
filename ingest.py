"""
ingest.py
---------
Step 1 of the RAG pipeline: turn raw documents into a searchable vector store.

What this does, in plain terms:
1. Load every PDF/TXT file from the `data/` folder.
2. Split each document into small overlapping chunks (so the LLM only
   ever sees relevant snippets, not entire 100-page reports).
3. Convert each chunk into a vector (a list of numbers that represents
   its meaning) using a free, local embedding model.
4. Store all those vectors in a FAISS index on disk, so we don't have
   to re-embed everything every time we ask a question.

Run this once (or whenever you add new documents):
    python ingest.py
"""

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_DIR = Path("data")
VECTORSTORE_DIR = Path("vectorstore")

# Free, local embedding model — no API key needed, runs on your CPU.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    """Load every PDF and TXT file from the data/ folder.

    Each loaded chunk carries metadata (source filename + page number)
    which is what lets us show citations later.
    """
    documents = []

    for file_path in DATA_DIR.glob("**/*"):
        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())
        elif file_path.suffix.lower() == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents.extend(loader.load())

    if not documents:
        raise ValueError(
            f"No PDF or TXT files found in {DATA_DIR}/. "
            "Add your documents there before running ingest.py."
        )

    print(f"Loaded {len(documents)} document(s)/page(s) from {DATA_DIR}/")
    return documents


def split_documents(documents):
    """Break documents into overlapping chunks.

    Why overlap? So a sentence that gets cut in half at a chunk boundary
    still appears whole in at least one neighboring chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       # characters per chunk
        chunk_overlap=150,    # overlap between consecutive chunks
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def build_vectorstore(chunks):
    """Embed every chunk and save the FAISS index to disk."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    print("Embedding chunks (this can take a minute the first time)...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    VECTORSTORE_DIR.mkdir(exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    print(f"Vector store saved to {VECTORSTORE_DIR}/")


if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print("\nDone. You can now run: streamlit run app.py")
