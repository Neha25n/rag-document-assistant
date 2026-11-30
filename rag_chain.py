"""
rag_chain.py
------------
Given a question, retrieve relevant chunks and generate a grounded
answer — with three things most beginner RAG projects skip:

1. SOURCE CITATIONS — every answer shows exactly which file/page it
   came from, so a user (or an interviewer) can verify it.
2. CONFIDENCE SCORING — if the retrieved chunks aren't actually similar
   enough to the question, we say "not found in documents" instead of
   letting the LLM hallucinate an answer.
3. HYBRID RETRIEVAL — semantic (vector) search alone struggles with
   short, acronym-style queries (verified: "What is KDSIFD?" pulled the
   wrong section because it doesn't embed distinctively). This combines
   vector search with BM25 keyword search and fuses the two result
   lists, so exact-term queries and natural-language questions both
   work. See retrieval.py for the fusion logic.

This file has no UI — app.py imports `ask_question()` from here.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

import ingest
import retrieval

VECTORSTORE_DIR = "vectorstore"

TOP_K = 4             # final number of chunks used to generate the answer
CANDIDATE_POOL = 10    # chunks each retriever contributes before fusion

# --- Confidence threshold --------------------------------------------------
# This is a COSINE SIMILARITY score (bounded: ~0 = unrelated, ~1 =
# near-identical), computed directly via normalized dot products — not a
# raw FAISS distance. A raw distance's "good" and "bad" range depends on
# the embedding model and document set, which made the previous version
# of this threshold an arbitrary-looking magic number. Cosine similarity
# stays on the same meaningful scale no matter what you index.
#
# 0.30 was derived from real scores observed testing this project on two
# research papers:
#   - Correct, confident answers landed around:        ~0.60-0.65
#   - Same-topic-but-wrong-section matches landed at:   ~0.35-0.50
#   - Genuinely irrelevant chunks landed at:             ~0.15-0.20
# 0.30 sits between the last two bands: it filters out clearly-irrelevant
# matches while still letting the LLM see "same topic, maybe wrong
# section" content and judge for itself whether it can actually answer.
#
# Retune this against YOUR documents by checking the similarity numbers
# shown in the app's Sources panel. `python eval.py --sweep` grades the
# golden dataset at many thresholds and shows which maximizes measured
# accuracy, instead of eyeballing it.
SIMILARITY_THRESHOLD = 0.45


PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant that answers questions using ONLY the
context provided below. If the context does not contain the answer,
say clearly that you don't have enough information — do not guess.

Context:
{context}

Question: {question}

Answer concisely, using only the context above:"""
)


@dataclass
class Source:
    filename: str
    page: int | None
    snippet: str
    similarity: float  # cosine similarity to the question — higher is better


@dataclass
class RagAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)
    confident: bool = True
    # Best cosine similarity among all retrieved candidates — the exact
    # number the confidence gate compares to the threshold. Recorded so
    # eval.py can sweep thresholds offline from one run.
    best_similarity: float = 0.0


@dataclass
class Retrieval:
    """Result of the retrieval step alone (no LLM call). Used by
    eval.py and doc_check.py to test retrieval without spending API
    calls, and by ask_question() below."""

    docs: list  # fused top-K chunks (LangChain Documents), best first
    sources: list[Source]
    best_similarity: float


_vectorstore = None
_bm25_index = None
_bm25_chunks = None
_llm = None


def has_documents() -> bool:
    """Whether anything has been indexed yet.

    The Streamlit app checks this before letting the user ask a
    question — a brand-new session with zero uploads is a normal
    state now that documents can be added from the browser, not an
    edge case.
    """
    path = Path(VECTORSTORE_DIR)
    return path.exists() and any(path.iterdir())


def reset_vectorstore_cache():
    """Drop every cached retrieval structure so the next question
    reloads the vector store AND rebuilds the BM25 index from disk.

    Needed because app.py and rag_chain.py are imported once and
    reused across Streamlit reruns within the same process — without
    this, a newly uploaded document wouldn't be searchable until the
    whole app restarted.
    """
    global _vectorstore, _bm25_index, _bm25_chunks
    _vectorstore = None
    _bm25_index = None
    _bm25_chunks = None


def _load_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        if not has_documents():
            raise FileNotFoundError(
                "No documents have been indexed yet. Upload a PDF or TXT "
                "file first, or run ingest.py if you're using the CLI flow."
            )
        embeddings = ingest.get_embeddings()
        _vectorstore = FAISS.load_local(
            VECTORSTORE_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return _vectorstore


def _load_bm25():
    global _bm25_index, _bm25_chunks
    if _bm25_chunks is None:
        chunks = ingest.load_all_chunks()
        _bm25_index, _bm25_chunks = retrieval.build_bm25_index(chunks)
    return _bm25_index, _bm25_chunks


def _load_llm():
    global _llm
    if _llm is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. Get a free key at "
                "https://console.groq.com and put it in a .env file "
                "(see .env.example)."
            )
        # llama-3.1-8b-instant is fast and free-tier friendly.
        _llm = ChatGroq(model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0)
    return _llm


def retrieve(question: str) -> Retrieval:
    """Hybrid retrieval only — no confidence gate, no LLM call.

    Returns the fused top-K chunks, citation info for each, and the
    best cosine similarity found among ALL candidates."""
    vectorstore = _load_vectorstore()
    bm25_index, bm25_chunks = _load_bm25()
    embeddings = ingest.get_embeddings()

    # Both the query vector and every stored chunk vector are unit
    # length (see ingest.NormalizedEmbeddings), so a plain dot product
    # between them IS their exact cosine similarity — no assumptions
    # needed about what score convention any particular vector-store
    # library uses internally.
    query_vector = embeddings.embed_query(question)

    # --- Semantic candidates: FAISS is used only to shortlist nearby
    #     chunks efficiently via its approximate-nearest-neighbor
    #     index; we compute the exact similarity ourselves below. ---
    vector_candidates = [
        doc for doc, _ in vectorstore.similarity_search_with_score(question, k=CANDIDATE_POOL)
    ]

    # --- Keyword candidates: catches acronyms/exact terms that
    #     semantic search alone can miss. ---
    bm25_candidates = retrieval.bm25_search(bm25_index, bm25_chunks, question, CANDIDATE_POOL)

    all_candidates = {}
    for doc in vector_candidates + bm25_candidates:
        all_candidates[retrieval.chunk_key(doc)] = doc

    if not all_candidates:
        return Retrieval(docs=[], sources=[], best_similarity=0.0)

    # Exact cosine similarity for every unique candidate, computed once.
    similarity_by_key = {}
    for key, doc in all_candidates.items():
        doc_vector = embeddings.embed_documents([doc.page_content])[0]
        similarity_by_key[key] = sum(q * d for q, d in zip(query_vector, doc_vector))

    best_similarity = max(similarity_by_key.values())

    # --- Fuse the two ranked lists into one final context set. ---
    fused_docs = retrieval.reciprocal_rank_fusion(
        [vector_candidates, bm25_candidates], top_n=TOP_K
    )

    sources = [
        Source(
            filename=os.path.basename(doc.metadata.get("source", "unknown")),
            page=doc.metadata.get("page"),
            snippet=doc.page_content[:200].strip() + "...",
            similarity=round(similarity_by_key[retrieval.chunk_key(doc)], 3),
        )
        for doc in fused_docs
    ]
    return Retrieval(docs=fused_docs, sources=sources, best_similarity=best_similarity)


def ask_question(question: str, threshold: float | None = None) -> RagAnswer:
    """Retrieve relevant chunks via hybrid search, check confidence,
    and generate a grounded, cited answer.

    threshold: override SIMILARITY_THRESHOLD for this call (eval.py
    uses this; normal app use leaves it None)."""
    threshold = SIMILARITY_THRESHOLD if threshold is None else threshold
    result = retrieve(question)

    if not result.docs:
        return RagAnswer(
            answer="No documents found. Upload a document first.",
            confident=False,
            best_similarity=0.0,
        )

    # --- Confidence check: gate on the best semantic similarity found
    #     among ALL candidates, independent of which chunks ultimately
    #     got used for context. ---
    if result.best_similarity < threshold:
        return RagAnswer(
            answer=(
                "I couldn't find anything in the documents that closely "
                "matches this question, so I won't guess. Try rephrasing, "
                "or this may genuinely not be covered in the source documents."
            ),
            sources=result.sources,
            confident=False,
            best_similarity=result.best_similarity,
        )

    # --- Generate the answer, grounded only in the fused context. ---
    context = "\n\n".join(
        f"[Source: {s.filename}, page {s.page}]\n{doc.page_content}"
        for doc, s in zip(result.docs, result.sources)
    )

    llm = _load_llm()
    chain = PROMPT | llm
    response = chain.invoke({"context": context, "question": question})

    return RagAnswer(
        answer=response.content,
        sources=result.sources,
        confident=True,
        best_similarity=result.best_similarity,
    )
