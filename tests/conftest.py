"""Shared fixtures: a deterministic fake embedding model (hashed bag of
words) so tests run offline in seconds, with no model download or API key."""
import re
import sys
import zlib
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingest  # noqa: E402
import rag_chain  # noqa: E402


class HashEmbeddings(Embeddings):
    D = 256

    def _v(self, text):
        v = [0.0] * self.D
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[zlib.crc32(tok.encode()) % self.D] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)


DOC_A = (
    "KDSIFD stands for K-means based Distributed Intermittent Sensor Fault Detection. "
    "It detects faulty nodes in wireless sensor networks using clustering of readings. " * 3
    + "\n\nSensor nodes exchange data using UDP over IP in the network. " * 4
)
DOC_B = "Cooking pasta requires boiling water and salt. Add the pasta and stir for ten minutes. " * 6


@pytest.fixture
def index(tmp_path, monkeypatch):
    """Fresh working dir with two documents indexed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ingest, "_embeddings", ingest.NormalizedEmbeddings(HashEmbeddings()))
    rag_chain.reset_vectorstore_cache()
    (tmp_path / "data").mkdir()
    a, b = tmp_path / "data" / "a.txt", tmp_path / "data" / "b.txt"
    a.write_text(DOC_A)
    b.write_text(DOC_B)
    ingest.ingest_files([a], rebuild=False)
    ingest.ingest_files([b], rebuild=False)
    rag_chain.reset_vectorstore_cache()
    yield tmp_path
    rag_chain.reset_vectorstore_cache()
