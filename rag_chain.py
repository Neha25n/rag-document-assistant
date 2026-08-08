"""
rag_chain.py
------------
Step 2 of the RAG pipeline: given a question, retrieve relevant chunks
and generate a grounded answer — with two things most beginner RAG
projects skip:

1. SOURCE CITATIONS — every answer shows exactly which file/page it
   came from, so a user (or an interviewer) can verify it.
2. CONFIDENCE SCORING — if the retrieved chunks aren't actually similar
   enough to the question, we say "not found in documents" instead of
   letting the LLM hallucinate an answer.

This file has no UI — app.py imports `ask_question()` from here.
"""

import os
from dataclasses import dataclass, field

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

VECTORSTORE_DIR = "vectorstore"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Below this similarity score, we don't trust the retrieved chunks enough
# to answer. Tune this after looking at real scores for your documents —
# FAISS's default distance is "lower = more similar", so this is a
# maximum-distance threshold, not a minimum-similarity one.
DISTANCE_THRESHOLD = 1.8

TOP_K = 4  # how many chunks to retrieve per question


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
    distance: float


@dataclass
class RagAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)
    confident: bool = True


_vectorstore = None
_llm = None


def _load_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        _vectorstore = FAISS.load_local(
            VECTORSTORE_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return _vectorstore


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
        _llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    return _llm


def ask_question(question: str) -> RagAnswer:
    """Retrieve relevant chunks, check confidence, and generate an answer."""
    vectorstore = _load_vectorstore()

    # similarity_search_with_score returns (document, distance) pairs.
    results = vectorstore.similarity_search_with_score(question, k=TOP_K)

    if not results:
        return RagAnswer(answer="No documents found. Run ingest.py first.", confident=False)

    best_distance = min(score for _, score in results)

    sources = [
        Source(
            filename=os.path.basename(doc.metadata.get("source", "unknown")),
            page=doc.metadata.get("page"),
            snippet=doc.page_content[:200].strip() + "...",
            distance=round(float(score), 3),
        )
        for doc, score in results
    ]

    # --- Confidence check: don't answer if nothing is actually relevant ---
    if best_distance > DISTANCE_THRESHOLD:
        return RagAnswer(
            answer=(
                "I couldn't find anything in the documents that closely "
                "matches this question, so I won't guess. Try rephrasing, "
                "or this may genuinely not be covered in the source documents."
            ),
            sources=sources,
            confident=False,
        )

    # --- Generate the answer, grounded only in retrieved context ---
    context = "\n\n".join(
        f"[Source: {s.filename}, page {s.page}]\n{doc.page_content}"
        for (doc, _), s in zip(results, sources)
    )

    llm = _load_llm()
    chain = PROMPT | llm
    response = chain.invoke({"context": context, "question": question})

    return RagAnswer(answer=response.content, sources=sources, confident=True)
