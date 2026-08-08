"""
eval.py
-------
Step 3: the piece most beginner RAG projects skip.

Write down 15-20 questions you already know the answer to (from your
own documents), plus a few keywords that MUST appear in a correct
answer. This script runs all of them through the pipeline and reports
a score — this is what gives you a real number for your resume line
instead of a vague "it works".

Edit `eval_questions.json` with your own questions, then run:
    python eval.py
"""

import json
from pathlib import Path

from dotenv import load_dotenv

from rag_chain import ask_question

load_dotenv()

EVAL_FILE = Path("eval_questions.json")


def load_eval_set():
    with open(EVAL_FILE, encoding="utf-8") as f:
        return json.load(f)


def check_answer(answer_text: str, expected_keywords: list[str]) -> bool:
    """A simple pass/fail check: does the answer mention the expected
    keywords? This is intentionally simple so you can explain exactly
    how scoring works in an interview — swap in RAGAS later if you
    want a more rigorous metric.
    """
    answer_lower = answer_text.lower()
    return all(keyword.lower() in answer_lower for keyword in expected_keywords)


def run_eval():
    eval_set = load_eval_set()
    results = []

    for i, item in enumerate(eval_set, start=1):
        question = item["question"]
        expected_keywords = item["expected_keywords"]

        result = ask_question(question)
        passed = result.confident and check_answer(result.answer, expected_keywords)
        results.append(passed)

        status = "PASS" if passed else "FAIL"
        print(f"[{i}/{len(eval_set)}] {status} — {question}")
        if not passed:
            print(f"    Got: {result.answer[:150]}")

    accuracy = sum(results) / len(results) * 100
    print(f"\nAccuracy: {accuracy:.1f}% ({sum(results)}/{len(results)} passed)")
    return accuracy


if __name__ == "__main__":
    run_eval()
