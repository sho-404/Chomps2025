"""Offline tests for the grader-gold direction count in chomps.error_attribution.
Synthetic grades files only; the last test pins the stored counts when ../results exists."""
import csv
import json

import pytest

from chomps import error_attribution as E


def _grade(index, gold, sufficient, verdict):
    return {"index": index, "gold_factuality": gold,
            "pseudo_rag": {"relevance": "answers", "sufficient": sufficient, "verdict": verdict,
                           "note": "", "graders_agreed": True}}


@pytest.fixture
def grades(tmp_path):
    rows = [_grade("x-0", 0, True, "incorrect"),     # annotators accepted, graders reject
            _grade("x-1", 1, True, "correct"),       # annotators rejected, graders accept
            _grade("x-2", 0, True, "correct"),       # agreement
            _grade("x-3", 0, False, "incorrect"),    # insufficient span: not counted
            _grade("x-4", 1, True, "undecidable"),   # no verdict: not a disagreement
            _grade("x-5", 0, True, "incorrect")]
    p = tmp_path / "grades_english_test.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_direction_counts_only_sufficient_spans_with_a_verdict(grades):
    r = E.grader_gold_direction("english", path=grades)
    assert (r["n"], r["sufficient"], r["disagree"]) == (6, 5, 3)
    assert (r["gold_n_graded_incorrect"], r["gold_y_graded_correct"]) == (2, 1)
    assert r["pct_gold_n_graded_incorrect"] == 66.7


def test_write_direction_writes_one_row_per_language(grades, tmp_path, monkeypatch):
    monkeypatch.setattr(E, "grades_path", lambda lang: grades)
    out = E.write_direction(["english", "spanish"], out=tmp_path / "direction.csv")
    with open(out, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == E.DIRECTION_COLUMNS
    assert [r["lang"] for r in rows] == ["english", "spanish"]


@pytest.mark.skipif(not all(E.grades_path(lang).exists() for lang in ("english", "spanish")),
                    reason="stored grades files (../results/retrieval_eval) not present")
def test_stored_counts_match_the_manuscript():
    es, en = E.grader_gold_direction("spanish"), E.grader_gold_direction("english")
    assert (es["gold_n_graded_incorrect"], es["disagree"]) == (42, 58)
    assert (en["gold_n_graded_incorrect"], en["disagree"]) == (6, 8)
