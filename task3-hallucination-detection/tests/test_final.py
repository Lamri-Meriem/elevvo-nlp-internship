"""Checks that an interrupted test run only reuses complete scores."""
import pytest

import src.evaluation as evaluation
import src.final as final
from src.evaluation import load_split, save_scores

NAME = "nli_example"


@pytest.fixture
def rows(tmp_path, monkeypatch):
    """Validation rows, with scores saved in a temporary folder instead of the project."""
    rows = load_split("validation")
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(final, "ROOT", tmp_path)
    return rows


def example_scores(rows):
    answer = rows.index / len(rows)
    return rows[["record_id", "label"]].assign(
        answer=answer, answer_no_stop=rows.answer.str.len().rdiv(1).where(rows.similar_length))


def test_complete_scores_are_reused(rows):
    scores = example_scores(rows)
    save_scores(scores, "validation", NAME)
    assert final.saved_nli(rows, "validation", NAME).equals(scores)


def test_missing_scores_are_not_reused(rows):
    assert final.saved_nli(rows, "validation", NAME) is None


@pytest.mark.parametrize("damage", [
    lambda s: s.iloc[:-1],
    lambda s: s.iloc[::-1].reset_index(drop=True),
    lambda s: s.assign(answer=s.answer.where(s.index != 5)),
    lambda s: s.assign(answer_no_stop=float("nan")),
])
def test_incomplete_scores_are_not_reused(rows, damage):
    save_scores(damage(example_scores(rows)), "validation", NAME)
    assert final.saved_nli(rows, "validation", NAME) is None
