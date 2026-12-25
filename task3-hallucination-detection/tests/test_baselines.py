"""Checks that the simple models see only what they should."""
import pandas as pd
import pytest

from src.baselines import FullStopRule, LengthOnly, NotCopied, TfidfClassifier
from src.evaluation import load_split, pick_thresholds, score_rows, view
from src.metrics import evaluate

ROWS = pd.DataFrame({
    "record_id": [0, 0, 1, 1], "label": [0, 1, 0, 1],
    "question": ["Who sang it?"] * 2 + ["Which city?"] * 2,
    "evidence": ["The song was sung by Megadeth."] * 2 + ["He lives in Paris, France."] * 2,
    "answer": ["Megadeth", "Metallica sang it.", "Paris, France", "Par."]})


def test_rules():
    assert list(LengthOnly().score(ROWS, "answer")) == [1, 3, 2, 1]
    assert list(FullStopRule().score(ROWS, "answer")) == [0, 1, 0, 1]
    # "Par." is only part of a word in the evidence, so it does not count as copied
    assert list(NotCopied().score(ROWS, "answer")) == [0, 1, 0, 1]


def test_answer_only_model_ignores_the_evidence():
    train = pd.concat([ROWS] * 3, ignore_index=True)
    model = TfidfClassifier(evidence=False).fit(train)
    changed = ROWS.assign(evidence="Something else.", question="Other?")
    assert (model.score(ROWS, "answer") == model.score(changed, "answer")).all()
    model = TfidfClassifier(evidence=True).fit(train)
    assert (model.score(ROWS, "answer") != model.score(changed, "answer")).any()


@pytest.mark.parametrize("name", ["train", "test"])
def test_thresholds_only_come_from_validation(name):
    rows = load_split(name)
    with pytest.raises(ValueError):
        pick_thresholds(rows, rows)


def test_copying_has_no_skill_on_equal_copying_records():
    rows = load_split("validation")
    scores = score_rows(NotCopied().score, rows)
    for name, records in (("equal_copying", 138), ("equal_copying_neither", 119),
                          ("equal_copying_both", 19)):
        labels, values, _ = view(rows, scores, name)
        assert len(labels) == 2 * records
        assert evaluate(labels, values, 1)["auroc"] == 0.5
