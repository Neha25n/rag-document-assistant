"""
retrieval.py
------------
Hybrid retrieval: combines keyword search (BM25) with semantic vector
search, then fuses the two ranked lists with Reciprocal Rank Fusion
(RRF).

WHY THIS EXISTS — a real failure observed while testing this project:
asking "What is KDSIFD?" retrieved whichever passage happened to be
most semantically similar to that short phrase OVERALL, which turned
out to be the results/comparison section (where the acronym is
repeated many times) rather than the abstract, where it's actually
defined. Pure vector similarity struggles with short, acronym-style
queries because they don't embed very distinctively.

BM25 is a classic keyword-ranking algorithm that scores chunks by
exact term overlap — it's very good at exactly this case, because it
can surface a chunk simply for containing the literal token "kdsifd"
with high term-frequency significance, independent of overall semantic
phrasing.

Combining both and fusing with Reciprocal Rank Fusion — the same
general approach production hybrid-search systems (Elasticsearch,
Weaviate, etc.) use — gets the benefits of each: semantic matching for
natural-language questions, exact-term matching for acronyms, names,
and jargon that a paraphrase-based embedding model might not weight
heavily.
"""

import re
from collections import defaultdict

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """Lowercase, alphanumeric-only tokenization for BM25.

    Deliberately simple: BM25 just needs consistent tokens to count
    overlap between the query and each chunk. Lowercasing means
    "KDSIFD" and "kdsifd" match regardless of how the user types it.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25_index(chunks):
    """Build a BM25 index over the given chunks (list of Document).

    Returns (bm25_index, chunks) — chunks is returned alongside the
    index because BM25Okapi only returns scores by position, not the
    documents themselves, so the caller needs both to look up results.
    Returns (None, []) for an empty corpus rather than letting
    BM25Okapi raise on construction.
    """
    if not chunks:
        return None, chunks
    tokenized_corpus = [_tokenize(c.page_content) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, chunks


def bm25_search(bm25, chunks, query: str, k: int):
    """Return the top-k chunks by BM25 keyword relevance."""
    if not chunks or bm25 is None:
        return []
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:k]]


def chunk_key(doc):
    """A stable identity for a chunk, used to de-duplicate the same
    chunk when it's returned by both retrievers."""
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:80])


def reciprocal_rank_fusion(ranked_lists, k: int = 60, top_n: int = 4):
    """Merge several ranked lists of documents into one ranked list.

    Each document's fused score is the sum, across every list it
    appears in, of 1 / (k + rank) — rank is 1-indexed, so a document
    ranked #1 in a list contributes far more than one ranked #20. A
    chunk that scores well in BOTH lists (semantically relevant AND a
    strong keyword match) rises to the top; one that only one
    retriever found still gets a chance, just a smaller one.

    k=60 is the constant from the original RRF paper — it controls how
    quickly a list's contribution decays with rank. The exact value
    matters little in practice, which is part of why RRF is a popular,
    low-maintenance fusion method (no weights to tune per retriever).
    """
    scores = defaultdict(float)
    doc_by_key = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            key = chunk_key(doc)
            scores[key] += 1.0 / (k + rank)
            doc_by_key[key] = doc

    fused_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [doc_by_key[key] for key in fused_keys[:top_n]]
