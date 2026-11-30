# RAG Document Assistant

🌐 **Live Demo:** [Click here to view the website](https://rag-document-assistant-pehczdwamhfrtwnovndfjh.streamlit.app/)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-FAISS%20%2B%20BM25-informational)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Tests](https://img.shields.io/badge/tests-18%20passing-brightgreen)

A retrieval-augmented generation (RAG) application that answers questions about your own PDF and text documents. Every answer is cited with its file, page and similarity score, and the app declines to answer when the documents don't contain a close enough match.

![App screenshot](docs/screenshot1.png)
![App screenshot](docs/screenshot2.png)

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Author](#author)

## Features

- **Bring your own documents.** Upload PDF/TXT files or paste text in the sidebar. They are indexed immediately; nothing is tied to a fixed document set.
- **Hybrid retrieval.** Semantic search (FAISS) and keyword search (BM25) run together and are merged with Reciprocal Rank Fusion, so both natural-language questions and exact terms or acronyms work.
- **Source citations.** Each answer lists the chunks it was built from, with file name, page number and cosine similarity.
- **Confidence gate.** If the best similarity is below a calibrated threshold, the app refuses instead of letting the LLM guess. No LLM call is made in that case.
- **Ingestion health check.** After each upload: pages with no extractable text (scanned PDFs), near-empty, garbled and duplicate chunks.
- **Retrieval self-test.** The LLM writes questions from random chunks of a document and the app checks that the right chunk is retrieved (hit@k, MRR).
- **Reproducible evaluation.** A command-line runner scores a fixed question set (answer accuracy, refusal accuracy, retrieval hit rate), saves every run, and flags regressions against the previous one.
- **Threshold calibration.** A sweep re-grades one run at many thresholds so the cutoff is chosen from data.

## Architecture

```mermaid
flowchart TD
    subgraph Indexing
        A[PDF / TXT upload or pasted text] --> B[Parse and split<br/>800 chars, 150 overlap]
        B --> C[Embed with MiniLM<br/>unit-length vectors]
        C --> D[(FAISS index)]
        B --> E[(chunks.json<br/>for BM25)]
    end
    subgraph Query
        Q[User question] --> V[Vector search<br/>top 10]
        Q --> K[BM25 keyword search<br/>top 10]
        D -.-> V
        E -.-> K
        V --> F[Reciprocal Rank Fusion<br/>keep best 4]
        K --> F
        F --> G{Best cosine similarity<br/>at or above 0.45?}
        G -- yes --> L[Groq LLM answers<br/>from the 4 chunks]
        G -- no --> R[Refuse: not found<br/>in the documents]
        L --> O[Answer + cited sources]
        R --> O
    end
```

Embeddings are normalized to unit length, so a dot product between the question vector and a chunk vector is exactly their cosine similarity. That score is the confidence measure.

## Tech stack

| Layer | Choice |
| --- | --- |
| Language | Python 3.10+ |
| Orchestration | LangChain |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, no API key) |
| Vector store | FAISS (`faiss-cpu`) |
| Keyword search | `rank_bm25` (BM25Okapi) |
| LLM | Groq API, default model `openai/gpt-oss-20b`, temperature 0 |
| PDF parsing | `pypdf` |
| UI | Streamlit |
| Tests | pytest |

## Project structure

```
rag-document-assistant/
├── app.py                 Streamlit interface
├── workspace.css          UI styling
├── ingest.py              Loading, chunking, embedding, saving the index
├── retrieval.py           BM25 search and Reciprocal Rank Fusion
├── rag_chain.py           Retrieval, confidence gate, LLM call
├── eval.py                Golden-dataset evaluation and threshold sweep
├── doc_check.py           Ingestion health report and retrieval self-test
├── golden_dataset.json    Evaluation questions
├── requirements.txt
├── .env.example           Template for your API key
├── data/                  Your documents (PDFs are git-ignored)
├── vectorstore/           Generated index (git-ignored)
├── eval_results/          Saved evaluation runs (git-ignored)
└── tests/                 conftest.py, test_eval.py, test_doc_check.py
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- A free Groq API key from https://console.groq.com
- Internet access on first run (downloads the embedding model, about 90 MB)

### Installation

```bash
git clone https://github.com/Neha25n/rag-document-assistant
cd rag-document-assistant

python -m venv venv
# Windows PowerShell:  .\venv\Scripts\Activate.ps1
# macOS / Linux:       source venv/bin/activate

pip install -r requirements.txt
```

### Configure

Copy `.env.example` to `.env` and add your key:

```
GROQ_API_KEY=your_key_here
```

`.env` is git-ignored. Never commit it.

### Run

```bash
streamlit run app.py
```

Open http://localhost:8501.

## Usage

1. Upload one or more PDF/TXT files in the sidebar, or paste text. Check the health check panel for warnings.
2. Ask a question in the chat box. Specific questions work best, for example "What is a Multi-AZ deployment?".
3. Expand **Sources** under an answer to see the exact chunks, pages and similarity scores.
4. Use **Run retrieval self-test** to check how well a new document is retrieved.
5. **Clear all documents** resets the index.

To index files before starting the app, put them in `data/` and run `python ingest.py`.

## Configuration

| Setting | Where | Default | Purpose |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | `.env` | none (required) | Groq authentication |
| `GROQ_MODEL` | `.env` | `openai/gpt-oss-20b` | LLM used for answers; change it if Groq retires a model |
| `SIMILARITY_THRESHOLD` | `rag_chain.py` | `0.45` | Minimum best cosine similarity to answer |
| `TOP_K` | `rag_chain.py` | `4` | Chunks sent to the LLM |
| `CANDIDATE_POOL` | `rag_chain.py` | `10` | Candidates taken from each search before fusion |
| Chunk size / overlap | `ingest.py` | 800 / 150 characters | Text splitting |

## Evaluation

The evaluation set is a list of questions with expected keywords, an expected source file and page, and some deliberately unanswerable questions that the app should refuse.

```json
{
  "id": "ec2-acronym",
  "question": "What does EC2 stand for?",
  "expected_keywords": ["Elastic Compute Cloud"],
  "expected_source": "AWS EC2.pdf",
  "expected_page": 1,
  "tags": ["acronym"]
}
```

```bash
python eval.py                    # full run (calls the LLM)
python eval.py --retrieval-only   # retrieval and gate only, no LLM calls
python eval.py --sweep            # re-grade at many thresholds
python eval.py --judge            # LLM-grade items that have expected_answer
python eval.py --dataset other.json
python eval.py --min-accuracy 0.8 --fail-on-regression   # non-zero exit code for CI
```

Each run is saved in `eval_results/` and compared with the previous one; questions that passed before and fail now are reported as regressions.

### Results

Measured on a 27-question set written from AWS course slides (EC2, EBS, RDS, VPC): 20 answerable and 7 unanswerable questions.

| Metric | Result |
| --- | --- |
| Correct source page retrieved | 20 / 20 |
| Answers containing the expected keywords | 18 / 20 |
| Unanswerable questions correctly refused | 7 / 7 |

Notes on these numbers:

- A threshold sweep from 0.00 to 0.80 showed the best results between 0.40 and 0.60. At the initial guess of 0.30, only 5 of 7 unanswerable questions were refused: two cloud-related questions (Azure, Google Cloud) scored 0.37 and 0.35 against the AWS slides and were answered. The threshold is now 0.45.
- The threshold was chosen on the same 27 questions that are reported, so the figures are likely optimistic. The set is small.
- "Correct" means the expected keywords appear in the answer. It is a keyword check, not a human judgment.
- The slides used for the question set are not included in this repository. For your own documents, generate a starting set with `python doc_check.py "your.pdf" --selftest --export golden_dataset.json`, review and correct the questions, then run `python eval.py --sweep`.

### Checking new documents

```bash
python doc_check.py                         # health report for all indexed documents
python doc_check.py "file.pdf" --selftest   # also run the retrieval self-test
```

## Testing

```bash
pytest
```

18 unit tests cover grading logic, threshold re-grading, run comparison, dataset validation, health checks, question parsing and the evaluation CLI. They use a deterministic fake embedding model, so they run offline without an API key.

## Design decisions

| Decision | Reason |
| --- | --- |
| Hybrid BM25 + vector search | On a research paper, "What is KDSIFD?" returned the results section instead of the abstract that defines the acronym. Vector search alone handles rare acronyms poorly. |
| Cosine similarity as the confidence score | A raw FAISS distance has no fixed scale; the "good" range depends on the data. Normalized embeddings give a bounded score. |
| Threshold chosen from a sweep | The first value was a guess and let off-topic questions through. |
| Model name in configuration | Groq retired the originally used model, which produced 404 errors. |
| Local embedding model | No second API key, no cost, works offline after the first download. |
| Refusal without an LLM call | Saves cost and removes the chance of a made-up answer. |

## Limitations

- No OCR. Image-only pages (common in slide decks) cannot be searched; the health check reports them.
- It answers questions about specific passages. Whole-corpus requests such as "summarize everything" are usually refused because no single chunk matches.
- Each question is answered independently; chat history is displayed but not sent back to the model.
- The index is stored in one local folder shared by all users of the app, so it is designed for a single user. A public deployment needs per-user storage or a read-only demo mode.
- On Streamlit Community Cloud the file system is temporary, so uploads are lost on restart.
- Only PDF and TXT are supported.
- Evaluation is small and keyword-based (see Results).

## Roadmap

- [ ] Hide unrelated sources and skip near-empty chunks at indexing time
- [ ] Per-document summaries and OCR for image-only pages
- [ ] Cross-encoder re-ranking of the fused results
- [ ] Conversation memory for follow-up questions
- [ ] Per-user indexes and a read-only demo mode for deployment
- [ ] Larger evaluation set with held-out questions

## Author

Neha Kumari, B.Tech Computer Science and Engineering, C. V. Raman Global University.
GitHub: [@Neha25n](https://github.com/Neha25n)