"""Checks on the NLI experiments with a fake model, so no real model is loaded."""
import json

import numpy as np
import pandas as pd

from src.data import load_config
from src.evaluation import load_split
from src.experiments import sentence_by_sentence, whole_evidence, wrong_evidence, wrong_summary


class FakeNli:
    """Entailment is 0.9 when the answer is found in the premise, otherwise 0.2."""
    def predict(self, premises, texts):
        e = np.array([0.9 if t in p else 0.2 for p, t in zip(premises, texts)])
        return {"entailment": e, "neutral": 1 - e, "contradiction": 0 * e}


def test_wrong_evidence_never_comes_from_a_linked_record():
    rows = load_split("validation")
    swapped = wrong_evidence(rows, load_config()["seed"])
    assert (swapped.groupby(rows.record_id).nunique() == 1).all()
    groups_of = rows.groupby("evidence").group_id.agg(set)
    assert not any(g in groups_of[e] for g, e in zip(rows.group_id, swapped))
    assert sorted(swapped) == sorted(rows.evidence)


def test_scores_line_up_with_their_rows():
    rows = load_split("validation").iloc[:400]
    whole = whole_evidence(FakeNli(), rows, False)
    expected = [0.1 if a in e else 0.8 for a, e in zip(rows.answer, rows.evidence)]
    assert np.allclose(whole.answer, expected)
    assert (whole.answer_no_stop.notna() == rows.similar_length).all()
    parts = sentence_by_sentence(FakeNli(), rows, False)
    # an answer inside one sentence is also inside the whole evidence
    assert (parts.answer >= whole.answer - 1e-9).all()
    assert (np.isclose(parts.answer, expected)).mean() > 0.95


def test_wrong_summary_separates_the_classes_and_can_be_saved():
    rows = pd.DataFrame({"label": [0, 1, 0, 1]})
    scores = lambda values: pd.DataFrame({
        "answer": np.array(values, "float32"), "answer_entailment": 1 - np.array(values),
        "answer_neutral": values, "answer_contradiction": [0.0] * 4})
    result = wrong_summary(rows, scores([0.1, 0.8, 0.3, 0.9]), scores([0.9, 0.9, 0.9, 0.9]), 0.85, 42)
    assert np.isclose(result["right"]["mean_change"], 0.7)
    assert np.isclose(result["hallucinated"]["mean_change"], 0.05)
    assert result["hallucinated"]["flagged_real"] == 0.5
    json.dumps(result, default=float)
