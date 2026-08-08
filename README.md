# RAG Document Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers questions
about your own documents — with **source citations** and **confidence
scoring**, so it never silently makes things up.

## Why this project (and not a basic "chat with PDF" clone)

Most beginner RAG demos just answer questions. This one:
- **Cites its sources** — every answer shows which file and page it came from.
- **Knows when it doesn't know** — if retrieved chunks aren't similar enough
  to the question, it says so instead of hallucinating.
- **Is measured, not just demoed** — `eval.py` runs a real test set and
  reports an accuracy score.

## Architecture

```
Documents (PDF/TXT)
      │
      ▼
Text Splitter (chunking, with overlap)
      │
      ▼
Embeddings (sentence-transformers, local & free)
      │
      ▼
FAISS Vector Store  ──▶  Retrieval (top-k similarity search)
                              │
                    Confidence check (distance threshold)
                              │
                 ┌────────────┴────────────┐
                 │                          │
         Confident: generate         Not confident:
         answer with Groq LLM        say "not found"
                 │
                 ▼
         Answer + cited sources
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

3. Add your documents (PDF or TXT) to the `data/` folder.

4. Build the vector store:
   ```
   python ingest.py
   ```

5. Run the app:
   ```
   streamlit run app.py
   ```

## Evaluating it

Edit `eval_questions.json` with 15-20 real questions your documents can
answer, plus keywords that should appear in a correct answer. Then:
```
python eval.py
```
This prints a pass/fail per question and a final accuracy percentage —
use this number in your resume line.

## Resume line

> Built a RAG-based document Q&A assistant using LangChain, FAISS, and
> Groq, with page-level source citations and confidence-based
> hallucination guarding — achieved X% accuracy on a self-designed
> 20-question evaluation set.

## Possible extensions (if you have more time)

- Swap keyword-match evaluation in `eval.py` for the RAGAS library
  (faithfulness, context precision) for a more rigorous metric.
- Add hybrid search (BM25 + embeddings) for better retrieval.
- Add re-ranking with a cross-encoder model.
- Support multi-document conflict detection ("Doc A says X, Doc B says Y").
