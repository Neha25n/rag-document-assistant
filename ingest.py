"""
ingest.py
---------
Turns raw documents into a searchable vector store.

What this does, in plain terms:
1. Load a PDF/TXT file.
2. Split it into small overlapping chunks (so the LLM only ever sees
   relevant snippets, not entire 100-page reports).
3. Convert each chunk into a vector (a list of numbers that represents
   its meaning) using a free, local embedding model — normalized to
   unit length, which is what lets rag_chain.py compute an exact,
   bounded cosine-similarity confidence score instead of an
   arbitrary-magnitude raw distance.
4. Store all those vectors in a FAISS index on disk, so we don't have
   to re-embed everything every time we ask a question.
5. Also save the raw chunk text/metadata to vectorstore/chunks.json —
   rag_chain.py uses this to build a BM25 keyword index alongside the
   vector index, for hybrid search (see retrieval.py).

This file works two ways:

1. As a CLI — drop files into data/ and run `python ingest.py` to
   (re)build the vector store from everything in that folder. Useful
   for pre-loading documents before a deployment.

2. As a library — app.py imports `ingest_files()` to add newly
   uploaded (or pasted) documents to the index on the fly, from inside
   the running Streamlit app, with no terminal access needed.
"""

import json
import math
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

DATA_DIR = Path("data")
VECTORSTORE_DIR = Path("vectorstore")
CHUNKS_FILE = VECTORSTORE_DIR / "chunks.json"

# Free, local embedding model — no API key needed, runs on your CPU.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SUPPORTED_EXTENSIONS = (".pdf", ".txt")


class NormalizedEmbeddings(Embeddings):
    """Wraps another Embeddings model and L2-normalizes every vector to
    unit length.

    Normalizing is what lets rag_chain.py treat a plain dot product
    between two vectors as their exact cosine similarity (for unit
    vectors, dot product == cosine similarity) — a bounded, portable
    confidence score, instead of a raw distance whose "good" and "bad"
    values depend on the embedding model and document set.
    """

    def __init__(self, inner: Embeddings):
        self._inner = inner

    @staticmethod
    def _normalize(vector):
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self._normalize(v) for v in self._inner.embed_documents(texts)]

    def embed_query(self, text):
        return self._normalize(self._inner.embed_query(text))


# Cached so repeated uploads in one session don't reload the model each time.
_embeddings = None


def get_embeddings() -> Embeddings:
    """The single embeddings instance used everywhere — ingestion AND
    querying must use the exact same one, or the normalized-vector math
    in rag_chain.py silently breaks."""
    global _embeddings
    if _embeddings is None:
        _embeddings = NormalizedEmbeddings(HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME))
    return _embeddings


def load_file(file_path: Path):
    """Load a single PDF or TXT file into LangChain Document objects.

    Each resulting Document carries metadata (source filename + page
    number for PDFs) — that's what lets rag_chain.py show citations.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    elif suffix == ".txt":
        return TextLoader(str(file_path), encoding="utf-8").load()
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Only {SUPPORTED_EXTENSIONS} are supported."
        )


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


def vectorstore_exists() -> bool:
    """Whether a vector store has already been built and saved to disk."""
    return VECTORSTORE_DIR.exists() and any(VECTORSTORE_DIR.iterdir())


def load_all_chunks() -> list[Document]:
    """Every chunk indexed so far, reconstructed from chunks.json.

    This is what rag_chain.py uses to (re)build the BM25 keyword index
    on startup — BM25 needs the full corpus, not just the latest
    upload, and FAISS alone doesn't expose a clean way to list every
    document it holds, so we keep this side file in sync instead.
    """
    if not CHUNKS_FILE.exists():
        return []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        raw = json.load(f)
    return [Document(page_content=r["page_content"], metadata=r["metadata"]) for r in raw]


def _save_all_chunks(chunks: list[Document]):
    VECTORSTORE_DIR.mkdir(exist_ok=True)
    raw = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(raw, f)


def ingest_files(file_paths, rebuild: bool = False) -> int:
    """Add one or more files to the vector store (and the BM25 chunk list).

    file_paths: list of Path objects pointing at PDF/TXT files already
                saved to disk (e.g. inside data/).
    rebuild: if True, throw away any existing vector store and build a
             fresh one from just these files. If False (the default),
             embed these files and ADD them on top of whatever is
             already indexed — this is what lets a user upload more
             documents later without losing earlier ones.

    Returns the number of chunks added.
    """
    if not file_paths:
        return 0

    documents = []
    for file_path in file_paths:
        documents.extend(load_file(Path(file_path)))

    chunks = split_documents(documents)
    embeddings = get_embeddings()

    if not rebuild and vectorstore_exists():
        vectorstore = FAISS.load_local(
            str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True
        )
        vectorstore.add_documents(chunks)
        all_chunks = load_all_chunks() + chunks
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)
        all_chunks = chunks

    VECTORSTORE_DIR.mkdir(exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    _save_all_chunks(all_chunks)
    return len(chunks)


def clear_vectorstore():
    """Delete the vector store (and chunks.json) on disk entirely
    (used by the UI's 'clear all documents' button)."""
    import shutil

    if VECTORSTORE_DIR.exists():
        shutil.rmtree(VECTORSTORE_DIR)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    file_paths = [
        p for p in sorted(DATA_DIR.glob("**/*")) if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not file_paths:
        raise ValueError(
            f"No PDF or TXT files found in {DATA_DIR}/. "
            "Add your documents there before running ingest.py."
        )

    print(f"Found {len(file_paths)} file(s) in {DATA_DIR}/")
    # rebuild=True here because the CLI entrypoint is meant to build fresh
    # from everything currently in data/, not append on top of a stale index.
    n_chunks = ingest_files(file_paths, rebuild=True)
    print(f"Vector store saved to {VECTORSTORE_DIR}/ ({n_chunks} chunks)")
    print("\nDone. You can now run: streamlit run app.py")
