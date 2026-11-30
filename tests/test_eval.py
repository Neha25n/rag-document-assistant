import json

import eval as ev


def rec(**kw):
    base = dict(id="x", question="q", answerable=True, tags=[], best_similarity=0.5,
                answer="ans", answer_correct=None, answer_problem=None,
                retrieval_hit=None, error=None, sources=[])
    base.update(kw)
    return base


def test_missing_keywords_case_insensitive():
    assert ev.missing_keywords("The K-MEANS method", ["k-means", "udp"]) == ["udp"]


def test_retrieval_hit_source_and_page():
    item = {"answerable": True, "expected_source": "A.pdf", "expected_page": 3}
    assert ev.retrieval_hit(item, [{"filename": "a.pdf", "page": 3}]) is True
    assert ev.retrieval_hit(item, [{"filename": "a.pdf", "page": 4}]) is False
    assert ev.retrieval_hit({"answerable": True}, []) is None
    assert ev.retrieval_hit({"answerable": False, "expected_source": "a"}, []) is None


def test_gate_regrades_at_any_threshold():
    r = rec(best_similarity=0.4, answer_correct=True)
    assert ev.evaluate_record(r, 0.3)["passed"] is True
    assert ev.evaluate_record(r, 0.5)["passed"] is False  # refused


def test_unanswerable_passes_only_when_refused():
    r = rec(answerable=False, best_similarity=0.2)
    assert ev.evaluate_record(r, 0.3)["passed"] is True
    assert ev.evaluate_record(r, 0.1)["passed"] is False


def test_wrong_answer_fails():
    r = rec(answer_correct=False, answer_problem="missing keywords: ['x']")
    assert ev.evaluate_record(r, 0.3)["passed"] is False


def test_sweep_and_best_threshold():
    recs = [rec(id="a", best_similarity=0.6, answer_correct=True),
            rec(id="b", answerable=False, best_similarity=0.2)]
    rows = ev.sweep(recs)
    assert ev.best_threshold(rows) in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55)
    assert max(r["passed"] for r in rows) == 2


def test_compare_runs_detects_regression_and_fix():
    cfg = {"threshold": 0.3}
    old = {"config": cfg, "records": [rec(id="a", answer_correct=True), rec(id="b", answer_correct=False)]}
    new = {"config": cfg, "records": [rec(id="a", answer_correct=False), rec(id="b", answer_correct=True), rec(id="c")]}
    c = ev.compare_runs(old, new)
    assert c["regressions"] == ["a"] and c["fixes"] == ["b"] and c["new_items"] == ["c"]


def test_load_dataset_validation(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([{"question": "REPLACE ME"}]))
    import pytest
    with pytest.raises(ValueError):
        ev.load_dataset(p)
    p.write_text(json.dumps([{"id": "a", "question": "q1"}, {"id": "a", "question": "q2"}]))
    with pytest.raises(ValueError):
        ev.load_dataset(p)


def test_shipped_golden_dataset_is_valid():
    items = ev.load_dataset("golden_dataset.json") if False else ev.load_dataset(
        __import__("pathlib").Path(__file__).resolve().parent.parent / "golden_dataset.json")
    assert any(not i["answerable"] for i in items) and any(i["answerable"] for i in items)


def test_end_to_end_retrieval_only(index, tmp_path, capsys):
    ds = tmp_path / "g.json"
    ds.write_text(json.dumps([
        {"id": "kd", "question": "What does KDSIFD stand for?", "expected_source": "a.txt"},
        {"id": "oos", "question": "quantum chromodynamics lagrangian", "answerable": False},
    ]))
    code = ev.main(["--dataset", str(ds), "--retrieval-only", "--threshold", "0.0", "--no-save"])
    out = capsys.readouterr().out
    # Hash embeddings give arbitrary similarities, so pin the gate open and
    # check the plumbing: answerable item passes, the unanswerable one is
    # (correctly) flagged as wrongly answered, and the report is produced.
    assert code == 0
    assert "[PASS] kd" in out and "[FAIL] oos" in out and "Retrieval hit rate" in out


def test_min_accuracy_exit_code_and_history(index, tmp_path):
    ds = tmp_path / "g.json"
    ds.write_text(json.dumps([{"id": "kd", "question": "What does KDSIFD stand for?", "expected_source": "nope.pdf"}]))
    assert ev.main(["--dataset", str(ds), "--retrieval-only", "--min-accuracy", "0.9"]) == 1
    assert list((tmp_path / "eval_results").glob("run-*.json"))
