# RAG Document Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers questions
about your own documents — with **source citations** and **confidence
scoring**, so it never silently makes things up.

## Why this project (and not a basic "chat with PDF" clone)

Most beginner RAG demos just answer questions. This one:
- **Cites its sources** — every answer shows which file and page it came from.
- **Knows when it doesn't know** — if retrieved chunks aren't similar enough
  to the question, it says so instead of hallucinating.
- **Uses hybrid retrieval, not just vector search** — semantic (vector)
  search alone struggles with short, acronym-style queries. Testing this
  project found exactly that failure: asking "What is KDSIFD?" retrieved
  the results section (where the acronym is repeated often) instead of
  the abstract, where it's actually defined. Adding BM25 keyword search
  alongside vector search, fused with Reciprocal Rank Fusion, fixes this
  — see `retrieval.py`.
- **Uses a principled, bounded confidence score** — cosine similarity
  (0 = unrelated, ~1 = near-identical), computed directly via normalized
  embeddings, instead of a raw distance whose "good"/"bad" range depends
  on the embedding model and document set. See the threshold derivation
  in `rag_chain.py`.
- **Is measured, not just demoed** — a re-runnable golden dataset with
  regression tracking, plus automatic checks on every new upload.
- **Lets anyone add their own documents from the browser** — upload a
  PDF/TXT or paste text directly in the app; no terminal access needed.

## Architecture

```
Documents (PDF/TXT)
      │
      ▼
Text Splitter (chunking, with overlap)
      │
      ▼
Normalized Embeddings (sentence-transformers, local & free)
      │
      ├──────────────────────────────┐
      ▼                               ▼
FAISS Vector Store              BM25 Keyword Index
(semantic similarity)           (exact term matching)
      │                               │
      └───────────────┬───────────────┘
                       ▼
         Reciprocal Rank Fusion (retrieval.py)
                       │
         Confidence check (cosine similarity threshold)
                       │
          ┌────────────┴────────────┐
          │                          │
  Confident: generate         Not confident:
  answer with Groq LLM        say "not found"
          │
          ▼
  Answer + cited sources (with similarity scores)
```

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Get a free Groq API key at https://console.groq.com, then:
   ```
   cp .env.example .env
   # paste your key into .env
   ```

3. Run the app:
   ```
   streamlit run app.py
   ```

4. In the sidebar, upload a PDF/TXT file (or paste text directly) —
   it's indexed immediately, and you can start asking questions as
   soon as it finishes. Upload more documents any time; a
   "Clear all documents" button resets the index if you want to start
   over.

### Alternative: pre-load documents from the command line

If you'd rather index a batch of documents before starting the app
(e.g. to prepare a deployment), drop PDF/TXT files into `data/` and run:
```
python ingest.py
```
This rebuilds the vector store from everything in `data/`. The app
will pick it up automatically — you can still upload more documents
on top of it once it's running.

### Note on hosted deployments

Streamlit Community Cloud's filesystem is ephemeral — anything
uploaded through the app (including the vector store built from it)
is lost when the app restarts or redeploys. For a persistent public
demo, pre-load your documents with `python ingest.py` and commit
`data/` and `vectorstore/` before deploying, or accept that uploads
only last for the current session.

## Testing and evaluation

Three layers, each answering a different question:

**1. Golden dataset — "did my change make the pipeline better or worse?"**
`golden_dataset.json` holds questions with known answers (expected
keywords, source file and page, and some `"answerable": false`
questions the documents do NOT cover). Re-run it whenever you change
chunk size, the embedding model, retrieval or the threshold:
```
python eval.py                    # full run (uses the LLM)
python eval.py --retrieval-only   # free: retrieval + confidence gate only
python eval.py --sweep            # calibrate SIMILARITY_THRESHOLD from data
python eval.py --judge            # LLM-grade items that have expected_answer
python eval.py --min-accuracy 0.8 --fail-on-regression
```
Every run is saved in `eval_results/` and diffed against the previous
one, so a question that used to pass and now fails is flagged as a
REGRESSION. The shipped dataset is written for the sample paper in
`data/`; for your own documents, build a new one (below) — a golden
set is always specific to its document set. Grow it toward 50+
questions for numbers you can trust.

**2. New-document checks — "did this upload ingest properly?"**
Runs automatically in the app after every upload (the *Document
health check* panel), and from the CLI:
```
python doc_check.py                          # health report, all documents
python doc_check.py "file.pdf" --selftest    # + LLM-generated question retrieval test
python doc_check.py "file.pdf" --selftest --export golden_dataset.json
```
The health report catches scanned PDFs with no extractable text,
junk/duplicate/tiny chunks. The self-test has the LLM write questions
from random chunks and checks the right chunk is retrieved (hit@k,
MRR). `--export` appends those questions to the golden dataset marked
`needs_review` — read and correct them before trusting them.
(Generated questions reuse the passage's wording, so this is an
optimistic retrieval test; it catches broken ingestion, not subtle
retrieval weaknesses.)

**3. Unit tests — "is the code itself correct?"**
```
pytest
```
Runs offline with a fake embedding model (no download, no API key).

## Resume line

> Built a RAG-based document Q&A assistant using LangChain, FAISS, and
> Groq, with page-level source citations and confidence-based
> hallucination guarding — achieved X% accuracy on a self-designed
> 20-question evaluation set.

## Migrating from an older vector store

This version changed how embeddings are stored (normalized to unit
length, for exact cosine-similarity scoring) and added `chunks.json`
for the BM25 keyword index. A `vectorstore/` folder built before this
change is incompatible — delete it (or click "Clear all documents" in
the app) and re-ingest your documents once.

## Possible extensions (if you have more time)

- Swap keyword-match evaluation in `eval.py` for the RAGAS library
  (faithfulness, context precision) for a more rigorous metric.
- Add re-ranking with a cross-encoder model on top of the fused
  candidates, for even better precision on ambiguous queries.
- Support multi-document conflict detection ("Doc A says X, Doc B says Y").
- Run `python eval.py --sweep` on a 50+ question golden set to calibrate
  `SIMILARITY_THRESHOLD` instead of the current eyeballed default.
