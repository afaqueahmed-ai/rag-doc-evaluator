import csv
from pathlib import Path

import rag

ROOT = Path(__file__).resolve().parent.parent


def sample_index():
    data = (ROOT / "sample_data/handbook.txt").read_bytes()
    return rag.BM25(rag.make_chunks(rag.load_pages("handbook.txt", data)))


def test_retrieves_correct_page():
    assert sample_index().search("minimum attendance")[0].page == 1


def test_refuses_unknown_question():
    index = sample_index()
    question = "What is the hostel fee?"
    assert rag.extractive_answer(question, index.search(question)) == rag.NOT_FOUND


def test_citation_number_does_not_count_as_keyword():
    rows = [{"question": "attendance", "expected_keywords": "1", "expected_page": "1"}]
    result = rag.evaluate(rows, sample_index(), lambda q, h: "Required. [page 1]")[0]
    assert not result["correct"]


def test_sample_evaluation_runs():
    with open(ROOT / "sample_data/eval_questions.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    results = rag.evaluate(rows, sample_index(), rag.extractive_answer)
    assert len(results) == len(rows)
