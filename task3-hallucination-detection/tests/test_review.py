"""Checks on the final flag and on views without records."""
import json

import numpy as np
import pytest

from src.charts import results
from src.data import ROOT, load_config
from src.evaluation import headline, load_scores, load_split, report, show
from src.review import final_model, review

SCORES = ROOT / "data" / "scores" / "validation" / f"{load_config()['review']['model']}.parquet"


def test_final_settings_match_the_validation_choice():
    chosen = load_config()["review"]
    assert chosen["threshold"] == results("validation")[chosen["model"]]["thresholds"]["rule"]


@pytest.mark.skipif(not SCORES.exists(), reason="needs saved scores, see README.md")
def test_flags_match_the_saved_validation_results():
    rows = load_split("validation")
    out = review(rows, final_model())
    saved = load_scores("validation", load_config()["review"]["model"])
    assert np.allclose(out.score, saved.answer)
    m = results("validation")[load_config()["review"]["model"]]["rule"]["full"]
    assert int(out.needs_human_review.sum()) == m["tp"] + m["fp"]


def test_a_view_without_records_is_reported_as_none():
    rows = load_split("validation")
    rows = rows[~rows.both_copied].iloc[:100].reset_index(drop=True)
    scores = rows[["record_id", "label"]].assign(answer=0.5, answer_no_stop=0.5)
    result = report(rows, scores, {"rule": 0.5, "best_f1": 0.4})
    assert result["rule"]["equal_copying_both"] is None
    assert result["rule"]["full"]["recall"] == 1
    json.dumps(headline(result), default=float)
    show({"example": result})
