from pathlib import Path

import doc_check
import ingest
import rag_chain


class FakeLLM:
    def __call__(self, prompt):
        # Echo a question built from the passage's own first words.
        passage = prompt.split("Passage:\n", 1)[1]
        words = passage.split()[:6]
        return '```json\n{"question": "What is said about %s?", "answer": "x"}\n```' % " ".join(words)


def test_parse_qa_handles_fences_and_rejects_bad():
    ok = doc_check.parse_qa('sure!\n```json\n{"question": "What does KDSIFD detect?", "answer": "faults"}\n```')
    assert ok["answer"] == "faults"
    assert doc_check.parse_qa("no json here") is None
    assert doc_check.parse_qa('{"question": "What does the passage say?", "answer": "a"}') is None
    assert doc_check.parse_qa('{"question": "short", "answer": "a"}') is None


def test_health_ok_for_normal_doc(index):
    h = doc_check.health_report("a.txt")
    assert h["chunks"] > 0 and h["ok"], h["issues"]


def test_health_flags_missing_and_junk(index):
    assert not doc_check.health_report("nothing.pdf")["ok"]
    junk = index / "data" / "junk.txt"
    junk.write_text("@@##$$%%^^&&**(( )) ---- ==== ~~~~ @@##$$%%^^&&**(( )) ---- ==== ~~~~")
    ingest.ingest_files([junk], rebuild=False)
    h = doc_check.health_report("junk.txt")
    assert h["garbled"] >= 1 and not h["ok"]


def test_health_detects_empty_pdf_pages():
    class P:
        def __init__(self, t, i): self.page_content, self.metadata = t, {"page": i}
    h = doc_check.health_report("x.pdf", chunks=[], pages=[P("", 0), P("  ", 1)])
    assert any("scanned" in i for i in h["issues"])


def test_selftest_finds_own_chunks(index):
    chunks = ingest.load_all_chunks()
    sample = doc_check.sample_chunks(chunks, "a.txt", 3)
    assert sample
    gen = doc_check.generate_questions(sample, FakeLLM())
    res = doc_check.selftest(gen, rag_chain.retrieve)
    assert res["n"] == len(gen) > 0
    assert res["hit_at_k"] == 1.0 and res["mrr"] > 0.5


def test_rank_of_miss():
    class D:
        def __init__(s, t): s.page_content, s.metadata = t, {"source": "s", "page": 0}
    assert doc_check.rank_of(D("a"), [D("b")]) is None
    assert doc_check.rank_of(D("a"), [D("b"), D("a")]) == 2


def test_export_appends_and_dedupes(tmp_path):
    rows = [{"question": "What is X?", "answer": "y", "source": "a.pdf", "page": 1}]
    p = tmp_path / "g.json"
    assert doc_check.export_to_golden(rows, p) == 1
    assert doc_check.export_to_golden(rows, p) == 0
    import json
    item = json.loads(p.read_text())[0]
    assert item["needs_review"] and item["expected_source"] == "a.pdf"
