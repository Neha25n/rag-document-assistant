"""
eval.py
-------
Golden-dataset evaluation: run a fixed set of questions with known
answers through the REAL pipeline and get numbers you can compare
before and after any change (chunk size, embedding model, retrieval
logic, threshold, prompt, ...).

Run it whenever the pipeline changes:

    python eval.py                      # full run (calls the LLM)
    python eval.py --retrieval-only     # free: no LLM calls, tests retrieval + the confidence gate
    python eval.py --sweep              # calibrate SIMILARITY_THRESHOLD from the data
    python eval.py --judge              # grade answers with an LLM when you only have a reference answer
    python eval.py --min-accuracy 0.8 --fail-on-regression   # exit code 1 -> usable in CI / pre-commit

Each run is saved to eval_results/ and automatically compared with the
previous run, so a change that breaks a previously-passing question
shows up immediately as a REGRESSION.

DATASET FORMAT (golden_dataset.json) — a list of items:

    {
      "id": "kdsifd-definition",                 optional, shown in reports
      "question": "What does KDSIFD stand for?",
      "expected_answer": "K-means-based Distributed Self-Intermittent Fault Diagnosis",
      "expected_keywords": ["K-means", "Intermittent"],   ALL must appear in the answer
      "expected_source": "mmpaper.pdf",          optional: file the answer must come from
      "expected_page": 0,                        optional: 0-indexed page, as shown in the app
      "answerable": true,                        false = correct behaviour is to REFUSE
      "tags": ["acronym"]                        optional, results are broken down by tag
    }

Include some "answerable": false questions (things the documents do
NOT cover). Without them there is nothing to measure the refusal side
of the confidence gate against, and threshold calibration is one-sided.

The dataset belongs to a specific document set — that is how
evaluation works everywhere. Bootstrap it for any new documents with
`python doc_check.py <file> --export golden_dataset.json`, then review
the generated entries by hand.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_DATASET = Path("golden_dataset.json")
RESULTS_DIR = Path("eval_results")

SWEEP_THRESHOLDS = [round(i * 0.05, 2) for i in range(0, 17)]  # 0.00 .. 0.80


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def load_dataset(path) -> list[dict]:
    """Load and normalize a golden dataset, with clear errors for bad input."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create a golden dataset (see the format at the "
            "top of eval.py) or generate a starting point with "
            "`python doc_check.py <file> --export golden_dataset.json`."
        )
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} must contain a non-empty JSON list of question objects.")

    items = []
    for n, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict) or not str(entry.get("question", "")).strip():
            raise ValueError(f"{path}: item #{n} needs a non-empty 'question'.")
        question = entry["question"].strip()
        if question.upper().startswith("REPLACE"):
            raise ValueError(f"{path}: item #{n} is still a placeholder ('{question[:40]}...').")
        items.append(
            {
                "id": str(entry.get("id") or f"q{n}"),
                "question": question,
                "expected_answer": entry.get("expected_answer"),
                "expected_keywords": list(entry.get("expected_keywords") or []),
                "expected_source": entry.get("expected_source"),
                "expected_page": entry.get("expected_page"),
                "answerable": bool(entry.get("answerable", True)),
                "tags": list(entry.get("tags") or []),
            }
        )
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate item ids found; ids must be unique.")
    return items


# ---------------------------------------------------------------------------
# Grading (pure functions — no LLM or index needed, so they are unit-tested)
# ---------------------------------------------------------------------------
def missing_keywords(answer_text: str, keywords: list[str]) -> list[str]:
    low = (answer_text or "").lower()
    return [k for k in keywords if k.lower() not in low]


def retrieval_hit(item: dict, sources: list[dict]) -> bool | None:
    """Did the retrieved chunks include the expected source (and page)?
    None when the item doesn't say where the answer lives."""
    if not item["answerable"] or not item.get("expected_source"):
        return None
    want = str(item["expected_source"]).lower()
    for s in sources:
        if str(s["filename"]).lower() != want:
            continue
        if item.get("expected_page") is None or s.get("page") == item["expected_page"]:
            return True
    return False


def evaluate_record(rec: dict, threshold: float) -> dict:
    """Decide pass/fail for one recorded result at a given threshold.

    The confidence gate is a pure function of best_similarity, so one
    ungated run can be re-graded at ANY threshold exactly — this is
    what makes the threshold sweep cheap."""
    answered = rec["best_similarity"] >= threshold
    if not rec["answerable"]:
        passed = not answered
        reason = "" if passed else "should have refused but answered"
        return {"answered": answered, "passed": passed, "reason": reason}

    if not answered:
        return {"answered": False, "passed": False, "reason": "refused (below confidence threshold)"}
    if rec.get("error"):
        return {"answered": True, "passed": False, "reason": f"error: {rec['error']}"}
    if rec["answer_correct"] is False:
        why = rec.get("answer_problem") or "answer did not match expectation"
        return {"answered": True, "passed": False, "reason": why}
    if rec.get("retrieval_hit") is False and rec["answer_correct"] is None:
        # No content check available, so retrieval is the only evidence.
        return {"answered": True, "passed": False, "reason": "expected source not retrieved"}
    return {"answered": True, "passed": True, "reason": ""}


def summarize(records: list[dict], threshold: float) -> dict:
    graded = [(r, evaluate_record(r, threshold)) for r in records]
    answerable = [(r, g) for r, g in graded if r["answerable"]]
    unanswerable = [(r, g) for r, g in graded if not r["answerable"]]
    hits = [r["retrieval_hit"] for r, _ in answerable if r.get("retrieval_hit") is not None]

    tags = {}
    for r, g in graded:
        for t in r.get("tags", []):
            bucket = tags.setdefault(t, [0, 0])
            bucket[1] += 1
            bucket[0] += int(g["passed"])

    return {
        "total": len(graded),
        "passed": sum(g["passed"] for _, g in graded),
        "answerable_total": len(answerable),
        "answerable_passed": sum(g["passed"] for _, g in answerable),
        "unanswerable_total": len(unanswerable),
        "unanswerable_passed": sum(g["passed"] for _, g in unanswerable),
        "retrieval_total": len(hits),
        "retrieval_hits": sum(1 for h in hits if h),
        # answered, but nothing verifies the content (no keywords / judge / source)
        "unverified": sum(
            1 for r, g in answerable
            if g["answered"] and r["answer_correct"] is None and r.get("retrieval_hit") is None
        ),
        "by_tag": {t: {"passed": p, "total": n} for t, (p, n) in tags.items()},
    }


def sweep(records: list[dict]) -> list[dict]:
    rows = []
    for t in SWEEP_THRESHOLDS:
        s = summarize(records, t)
        rows.append({"threshold": t, **{k: s[k] for k in (
            "passed", "total", "answerable_passed", "answerable_total",
            "unanswerable_passed", "unanswerable_total")}})
    return rows


def best_threshold(rows: list[dict]) -> float:
    """Highest overall accuracy; if several thresholds tie, take the middle
    of the tied range (more robust than either edge)."""
    top = max(r["passed"] for r in rows)
    tied = [r["threshold"] for r in rows if r["passed"] == top]
    return tied[len(tied) // 2]


def compare_runs(old: dict, new: dict) -> dict:
    """Diff two saved runs by item id."""
    def passed_map(run):
        return {r["id"]: evaluate_record(r, run["config"]["threshold"])["passed"] for r in run["records"]}

    o, n = passed_map(old), passed_map(new)
    common = set(o) & set(n)
    return {
        "regressions": sorted(i for i in common if o[i] and not n[i]),
        "fixes": sorted(i for i in common if not o[i] and n[i]),
        "new_items": sorted(set(n) - set(o)),
        "removed_items": sorted(set(o) - set(n)),
    }


# ---------------------------------------------------------------------------
# Running the pipeline
# ---------------------------------------------------------------------------
def llm_judge(question: str, expected: str, got: str) -> bool:
    import rag_chain

    prompt = (
        "You are grading an answer against a reference answer.\n\n"
        f"Question: {question}\nReference answer: {expected}\nCandidate answer: {got}\n\n"
        "Reply with exactly one word: CORRECT if the candidate conveys the same key facts "
        "as the reference (extra detail is fine), otherwise INCORRECT."
    )
    verdict = rag_chain._load_llm().invoke(prompt).content.strip().upper()
    return verdict.startswith("CORRECT")


def run_item(item: dict, gate_threshold: float, retrieval_only: bool, use_judge: bool) -> dict:
    import rag_chain

    rec = {
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "tags": item["tags"],
        "best_similarity": 0.0,
        "sources": [],
        "answer": None,
        "answer_correct": None,
        "answer_problem": None,
        "retrieval_hit": None,
        "error": None,
    }
    try:
        if retrieval_only:
            r = rag_chain.retrieve(item["question"])
            rec["best_similarity"] = r.best_similarity
            sources = r.sources
        else:
            a = rag_chain.ask_question(item["question"], threshold=gate_threshold)
            rec["best_similarity"] = a.best_similarity
            rec["answer"] = a.answer
            sources = a.sources
        rec["sources"] = [
            {"filename": s.filename, "page": s.page, "similarity": s.similarity} for s in sources
        ]
        rec["retrieval_hit"] = retrieval_hit(item, rec["sources"])

        # Content check — only meaningful when a real answer was generated.
        generated = (not retrieval_only) and rec["best_similarity"] >= gate_threshold
        if generated and item["answerable"]:
            problems = []
            if item["expected_keywords"]:
                missing = missing_keywords(rec["answer"], item["expected_keywords"])
                if missing:
                    problems.append(f"missing keywords: {missing}")
            if use_judge and item.get("expected_answer"):
                if not llm_judge(item["question"], item["expected_answer"], rec["answer"]):
                    problems.append("LLM judge: answer does not match reference")
            if item["expected_keywords"] or (use_judge and item.get("expected_answer")):
                rec["answer_correct"] = not problems
                rec["answer_problem"] = "; ".join(problems) or None
    except Exception as e:  # keep going: one API hiccup shouldn't lose the whole run
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def run_config(threshold: float, mode: str, dataset: Path) -> dict:
    import ingest
    import rag_chain

    chunks = ingest.load_all_chunks()
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "dataset": str(dataset),
        "threshold": threshold,
        "top_k": rag_chain.TOP_K,
        "candidate_pool": rag_chain.CANDIDATE_POOL,
        "embedding_model": ingest.EMBEDDING_MODEL_NAME,
        "chunk_count": len(chunks),
        "documents": sorted({Path(c.metadata.get("source", "?")).name for c in chunks}),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def pct(a: int, b: int) -> str:
    return f"{a}/{b}  {100 * a / b:5.1f}%" if b else "n/a"


def print_report(run: dict):
    cfg, recs = run["config"], run["records"]
    t = cfg["threshold"]
    print(f"\nDataset: {cfg['dataset']}   mode: {cfg['mode']}   threshold: {t}")
    print(f"Index: {cfg['chunk_count']} chunks from {len(cfg['documents'])} document(s): {', '.join(cfg['documents'])}\n")

    for r in recs:
        g = evaluate_record(r, t)
        mark = "PASS" if g["passed"] else "FAIL"
        hit = {True: "hit", False: "MISS", None: "-"}[r.get("retrieval_hit")]
        print(f"[{mark}] {r['id']:<26} sim={r['best_similarity']:.2f}  retrieval={hit:<4} {r['question'][:60]}")
        if not g["passed"]:
            print(f"        -> {g['reason']}")

    s = summarize(recs, t)
    print("\n" + "=" * 62)
    print(f"Answer accuracy (answerable):     {pct(s['answerable_passed'], s['answerable_total'])}")
    print(f"Refusal accuracy (unanswerable):  {pct(s['unanswerable_passed'], s['unanswerable_total'])}")
    print(f"Retrieval hit rate:               {pct(s['retrieval_hits'], s['retrieval_total'])}")
    print(f"OVERALL:                          {pct(s['passed'], s['total'])}")
    if s["unverified"]:
        print(f"\nNote: {s['unverified']} answered question(s) had no keywords, judge or expected_source,")
        print("so their content was NOT verified. Add expected_keywords for a real accuracy number.")
    if s["by_tag"]:
        print("\nBy tag:")
        for tag, b in sorted(s["by_tag"].items()):
            print(f"  {tag:<20} {pct(b['passed'], b['total'])}")


def print_comparison(cmp: dict, baseline_name: str):
    print(f"\nCompared with previous run ({baseline_name}):")
    if cmp["regressions"]:
        print(f"  REGRESSIONS (passed before, fail now): {', '.join(cmp['regressions'])}")
    if cmp["fixes"]:
        print(f"  Fixed (failed before, pass now):       {', '.join(cmp['fixes'])}")
    if not cmp["regressions"] and not cmp["fixes"]:
        print("  No change in pass/fail on shared questions.")
    if cmp["new_items"]:
        print(f"  New questions: {', '.join(cmp['new_items'])}")


def print_sweep(rows: list[dict], records: list[dict]):
    print("\nThreshold sweep (graded offline from one ungated run):")
    print(f"  {'thr':>5}  {'overall':>8}  {'answerable ok':>14}  {'unanswerable refused':>21}")
    for r in rows:
        print(
            f"  {r['threshold']:>5.2f}  {r['passed']:>3}/{r['total']:<4}  "
            f"{r['answerable_passed']:>6}/{r['answerable_total']:<7}  "
            f"{r['unanswerable_passed']:>9}/{r['unanswerable_total']:<10}"
        )
    best = best_threshold(rows)
    print(f"\nBest overall accuracy at threshold ~ {best}")
    n_unans = sum(1 for r in records if not r["answerable"])
    if n_unans == 0:
        print("WARNING: no unanswerable questions in the dataset, so the sweep only measures one side")
        print("         and will always favour a very low threshold. Add 'answerable': false items.")
    if len(records) < 30:
        print(f"WARNING: only {len(records)} questions — treat this as a rough guide, not a precise calibration.")


# ---------------------------------------------------------------------------
# Saving / history
# ---------------------------------------------------------------------------
def latest_run(exclude: Path | None = None) -> Path | None:
    if not RESULTS_DIR.exists():
        return None
    files = sorted(p for p in RESULTS_DIR.glob("run-*.json") if p != exclude)
    return files[-1] if files else None


def save_run(run: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the golden dataset through the RAG pipeline.")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--threshold", type=float, help="override SIMILARITY_THRESHOLD for this run")
    ap.add_argument("--retrieval-only", action="store_true", help="skip the LLM; test retrieval + gate only")
    ap.add_argument("--judge", action="store_true", help="LLM-grade answers that have an expected_answer")
    ap.add_argument("--sweep", action="store_true", help="calibrate the confidence threshold")
    ap.add_argument("--baseline", help="compare against this saved run instead of the latest one")
    ap.add_argument("--min-accuracy", type=float, help="exit 1 if overall accuracy is below this (0-1)")
    ap.add_argument("--fail-on-regression", action="store_true", help="exit 1 if any question regressed")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()
    import rag_chain

    if not rag_chain.has_documents():
        print("No documents are indexed. Upload documents in the app (or run ingest.py) first.")
        return 2
    items = load_dataset(args.dataset)

    threshold = rag_chain.SIMILARITY_THRESHOLD if args.threshold is None else args.threshold
    # A sweep needs every question answered (ungated) so each can be re-graded at any threshold.
    gate = -1.0 if args.sweep else threshold
    mode = "retrieval-only" if args.retrieval_only else ("sweep" if args.sweep else "full")

    records = []
    for n, item in enumerate(items, start=1):
        print(f"\r  running {n}/{len(items)}...", end="", flush=True, file=sys.stderr)
        records.append(run_item(item, gate, args.retrieval_only, args.judge))
    print("\r" + " " * 30 + "\r", end="", file=sys.stderr)

    run = {"config": run_config(threshold, mode, Path(args.dataset)), "records": records}
    print_report(run)
    if args.sweep:
        print_sweep(sweep(records), records)

    baseline_path = Path(args.baseline) if args.baseline else latest_run()
    regressed = False
    if baseline_path and baseline_path.exists():
        with open(baseline_path, encoding="utf-8") as f:
            cmp = compare_runs(json.load(f), run)
        print_comparison(cmp, baseline_path.name)
        regressed = bool(cmp["regressions"])

    if not args.no_save:
        print(f"\nSaved: {save_run(run)}")

    s = summarize(records, threshold)
    failed = False
    if args.min_accuracy is not None and s["total"] and s["passed"] / s["total"] < args.min_accuracy:
        print(f"\nFAILED: overall accuracy {s['passed'] / s['total']:.1%} is below --min-accuracy {args.min_accuracy:.0%}")
        failed = True
    if args.fail_on_regression and regressed:
        print("\nFAILED: one or more questions regressed.")
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
