"""
doc_check.py
------------
Automatic checks for NEWLY UPLOADED documents — no hand-written questions
needed, so it works for any document a user brings.

Two layers:

1. HEALTH REPORT (free, instant, no LLM). Did parsing and chunking work?
   - pages that extracted no text (scanned PDF -> would be unsearchable)
   - chunk count and length distribution, tiny/garbled/duplicate chunks
2. RETRIEVAL SELF-TEST (uses the LLM to write questions). Sample chunks
   from the document, have the LLM write a question that chunk answers,
   then check whether the pipeline retrieves that same chunk.
   Reported as hit@k (was it in the top-K?) and MRR (how high?).
   Caveat worth knowing: generated questions tend to reuse the
   passage's own wording, so this is an optimistic test of retrieval —
   good at catching broken ingestion/indexing, not a substitute for the
   hand-reviewed golden dataset (eval.py).

CLI:
    python doc_check.py                         # health report for everything indexed
    python doc_check.py "MP mmpaper.pdf"        # one document
    python doc_check.py "MP mmpaper.pdf" --selftest -n 8
    python doc_check.py "MP mmpaper.pdf" --selftest --export golden_dataset.json
        (appends the generated questions to a golden dataset, marked
         "needs_review": true — read them and fix/delete before trusting)
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import ingest
import retrieval

MIN_CHUNK_CHARS = 40          # shorter than this is almost certainly junk
MIN_PAGE_CHARS = 20           # a PDF page with less text than this is "empty"
MIN_ALNUM_RATIO = 0.6         # below this a chunk is mostly symbols/garbage


# ---------------------------------------------------------------------------
# 1. Health report
# ---------------------------------------------------------------------------
def health_report(filename: str, chunks: list | None = None, pages: list | None = None) -> dict:
    """Parse/chunk quality report for one document.

    chunks: the indexed chunks (defaults to everything in chunks.json,
            filtered to `filename`).
    pages:  raw loaded pages (PDF) so empty pages can be detected; pass
            None to skip that check.
    """
    if chunks is None:
        chunks = ingest.load_all_chunks()
    mine = [c for c in chunks if Path(c.metadata.get("source", "")).name == filename]

    lengths = [len(c.page_content) for c in mine]
    tiny = [c for c in mine if len(c.page_content.strip()) < MIN_CHUNK_CHARS]

    def alnum_ratio(text):
        stripped = re.sub(r"\s", "", text)
        return sum(ch.isalnum() for ch in stripped) / len(stripped) if stripped else 0.0

    garbled = [c for c in mine if alnum_ratio(c.page_content) < MIN_ALNUM_RATIO]
    seen, dupes = set(), 0
    for c in mine:
        key = re.sub(r"\s+", " ", c.page_content.strip().lower())
        dupes += key in seen
        seen.add(key)

    empty_pages = []
    if pages is not None:
        empty_pages = [
            p.metadata.get("page", i)
            for i, p in enumerate(pages)
            if len(p.page_content.strip()) < MIN_PAGE_CHARS
        ]

    issues = []
    if not mine:
        issues.append("no chunks indexed for this document")
    if pages is not None and pages and len(empty_pages) == len(pages):
        issues.append("NO text could be extracted — likely a scanned/image-only PDF (needs OCR)")
    elif empty_pages:
        issues.append(f"{len(empty_pages)} page(s) with no extractable text: {empty_pages[:10]}")
    if tiny:
        issues.append(f"{len(tiny)} very short chunk(s) (<{MIN_CHUNK_CHARS} chars)")
    if garbled:
        issues.append(f"{len(garbled)} chunk(s) that look like garbage (mostly symbols)")
    if dupes:
        issues.append(f"{dupes} duplicate chunk(s)")

    return {
        "filename": filename,
        "chunks": len(mine),
        "pages": None if pages is None else len(pages),
        "empty_pages": empty_pages,
        "min_len": min(lengths) if lengths else 0,
        "avg_len": round(sum(lengths) / len(lengths)) if lengths else 0,
        "max_len": max(lengths) if lengths else 0,
        "tiny": len(tiny),
        "garbled": len(garbled),
        "duplicates": dupes,
        "issues": issues,
        "ok": not issues,
    }


def load_pages(path: Path):
    """Re-parse the raw file (PDFs only) so empty pages can be detected.
    Returns None if the file is gone or not a PDF."""
    if path.suffix.lower() != ".pdf" or not path.exists():
        return None
    try:
        return ingest.load_file(path)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. Retrieval self-test with generated questions
# ---------------------------------------------------------------------------
QUESTION_PROMPT = (
    "Read the passage below and write ONE specific question that this passage "
    "answers, plus the short answer.\n"
    "Rules: the question must make sense on its own without seeing the passage "
    "(never say 'the passage', 'the text' or 'this document'); prefer a concrete "
    "fact, number, term or definition.\n"
    'Reply with JSON only: {{"question": "...", "answer": "..."}}\n\n'
    "Passage:\n{passage}"
)


def parse_qa(text: str) -> dict | None:
    """Pull {"question","answer"} out of an LLM reply, tolerating code
    fences and surrounding chatter. None if unusable."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    q, a = str(data.get("question", "")).strip(), str(data.get("answer", "")).strip()
    if len(q) < 10 or len(q.split()) < 4:
        return None
    if re.search(r"\b(the passage|the text|this document|the document)\b", q, re.I):
        return None
    return {"question": q, "answer": a}


def sample_chunks(chunks: list, filename: str, n: int, seed: int = 0) -> list:
    """Pick up to n substantive chunks spread across the document."""
    mine = [
        c for c in chunks
        if Path(c.metadata.get("source", "")).name == filename
        and len(c.page_content.strip()) >= 200
    ]
    if len(mine) <= n:
        return mine
    rng = random.Random(seed)
    # Evenly spaced picks (jittered) so the test covers the whole document.
    step = len(mine) / n
    picks = [mine[min(len(mine) - 1, int(i * step + rng.random() * step))] for i in range(n)]
    return list({id(p): p for p in picks}.values())  # de-duplicate, keep order


def generate_questions(chunks: list, llm_call) -> list[dict]:
    """llm_call(prompt) -> reply text. Injected so tests need no API."""
    out = []
    for c in chunks:
        qa = parse_qa(llm_call(QUESTION_PROMPT.format(passage=c.page_content[:1500])))
        if qa:
            out.append({**qa, "chunk": c})
    return out


def rank_of(target, docs: list) -> int | None:
    """1-based rank of `target` among retrieved docs, matched by chunk key."""
    want = retrieval.chunk_key(target)
    for i, d in enumerate(docs, start=1):
        if retrieval.chunk_key(d) == want:
            return i
    return None


def selftest(generated: list[dict], retrieve_fn) -> dict:
    """retrieve_fn(question) -> object with .docs (rag_chain.retrieve)."""
    rows = []
    for g in generated:
        r = retrieve_fn(g["question"])
        rank = rank_of(g["chunk"], r.docs)
        rows.append({
            "question": g["question"],
            "answer": g["answer"],
            "source": Path(g["chunk"].metadata.get("source", "")).name,
            "page": g["chunk"].metadata.get("page"),
            "rank": rank,
            "best_similarity": round(getattr(r, "best_similarity", 0.0), 3),
        })
    n = len(rows)
    hits = sum(1 for r in rows if r["rank"] is not None)
    return {
        "n": n,
        "hit_at_k": hits / n if n else 0.0,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n if n else 0.0,
        "rows": rows,
    }


def export_to_golden(rows: list[dict], path: Path) -> int:
    """Append generated questions to a golden dataset file (skips
    questions already present). Marked needs_review: they are
    LLM-written and should be checked by a human."""
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    have = {e["question"].strip().lower() for e in existing}
    added = 0
    for r in rows:
        if r["question"].strip().lower() in have:
            continue
        existing.append({
            "id": f"auto-{re.sub(r'[^a-z0-9]+', '-', r['source'].lower()).strip('-')}-{len(existing) + 1}",
            "question": r["question"],
            "expected_answer": r["answer"],
            "expected_source": r["source"],
            "expected_page": r["page"],
            "tags": ["auto-generated"],
            "needs_review": True,
        })
        added += 1
    path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return added


# ---------------------------------------------------------------------------
# Convenience wrapper used by the app
# ---------------------------------------------------------------------------
def check_new_document(path: Path) -> dict:
    """Health report for a just-ingested file (what app.py shows)."""
    return health_report(path.name, pages=load_pages(path))


def print_health(h: dict):
    status = "OK" if h["ok"] else "ISSUES"
    print(f"\n[{status}] {h['filename']}: {h['chunks']} chunks"
          + (f", {h['pages']} pages" if h["pages"] is not None else "")
          + f"; chunk length min/avg/max = {h['min_len']}/{h['avg_len']}/{h['max_len']}")
    for i in h["issues"]:
        print(f"    - {i}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Health-check and self-test indexed documents.")
    ap.add_argument("filename", nargs="?", help="indexed document name (default: all)")
    ap.add_argument("--selftest", action="store_true", help="LLM-generated question retrieval test")
    ap.add_argument("-n", type=int, default=8, help="questions to generate per document")
    ap.add_argument("--export", metavar="GOLDEN.json", help="append generated questions to a golden dataset")
    args = ap.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()
    import rag_chain

    if not rag_chain.has_documents():
        print("No documents are indexed.")
        return 2
    chunks = ingest.load_all_chunks()
    names = [args.filename] if args.filename else sorted(
        {Path(c.metadata.get("source", "")).name for c in chunks}
    )
    if args.filename and args.filename not in {Path(c.metadata.get("source", "")).name for c in chunks}:
        print(f"'{args.filename}' is not indexed. Indexed: {sorted({Path(c.metadata.get('source','')).name for c in chunks})}")
        return 2

    bad = False
    for name in names:
        h = health_report(name, chunks, load_pages(ingest.DATA_DIR / name))
        print_health(h)
        bad |= not h["ok"]

        if args.selftest:
            llm = rag_chain._load_llm()
            gen = generate_questions(sample_chunks(chunks, name, args.n), lambda p: llm.invoke(p).content)
            res = selftest(gen, rag_chain.retrieve)
            print(f"  retrieval self-test: {res['n']} questions, hit@{rag_chain.TOP_K} = "
                  f"{res['hit_at_k']:.0%}, MRR = {res['mrr']:.2f}")
            for r in res["rows"]:
                print(f"    rank={r['rank'] or 'MISS':<4} p{r['page']}  {r['question'][:80]}")
            if args.export:
                print(f"  exported {export_to_golden(res['rows'], Path(args.export))} question(s) to {args.export}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
