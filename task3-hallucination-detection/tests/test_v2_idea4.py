"""Idea 4 checks: what is uploaded, no leakage in the TF-IDF scores, and the balanced score."""
import numpy as np
import pandas as pd
import pytest

import src.v2.idea4 as idea4
from src.data import ROOT
from src.v2.data import DEV_FILE, load_dev, short_yes_no


@pytest.fixture(scope="module")
def rows():
    return idea4.claims()


def test_sizes_match_the_plan(rows):
    records = rows.groupby("set").record_id.nunique()
    assert records.to_dict() == {"validation": 1999, "train_hard": 323,
                                 "validation_short": 49, "train_short": 137}
    assert len(rows) == 5016 and rows.claim_id.is_unique


def test_upload_has_no_labels_and_no_hint_of_them(rows):
    table = idea4.upload_table(rows)
    assert list(table.columns) == ["claim_id", "evidence", "claim", "match_check", "speed_check"]
    label = rows.sort_values("claim_id").label.to_numpy()
    assert abs(np.corrcoef(label[:-1], label[1:])[0, 1]) < 0.05  # the order says nothing


def test_only_training_and_validation_records_are_uploaded(rows):
    dev = pd.read_parquet(DEV_FILE, columns=["record_id", "split"])
    assert set(dev.split) == {"train", "validation"}
    assert set(rows.record_id) <= set(dev.record_id)
    assert "NEW_TEST_FILE" not in (ROOT / "src" / "v2" / "idea4.py").read_text(encoding="utf-8")


def test_tfidf_never_saw_the_training_records_it_scores(monkeypatch):
    class Memory:
        def __init__(self, evidence):
            pass

        def fit(self, train):
            self.seen = set(train.group_id)
            return self

        def score(self, rows, column):
            return rows.group_id.isin(self.seen).to_numpy(float)

    monkeypatch.setattr(idea4, "TfidfClassifier", Memory)
    train = load_dev("train")
    full, cut = idea4.out_of_fold_tfidf(train, short_yes_no(train))
    assert (full == 0).all() and (cut == 0).all()


def test_balanced_score_gives_no_credit_for_preferring_a_word():
    short = short_yes_no(load_dev("train"))
    always_no = idea4.balanced_auroc(short, (short.answer == "yes").astype(float))
    assert always_no["balanced_auroc"] == 0.5 and always_no["ci"] == [0.5, 0.5]
    assert idea4.balanced_auroc(short, short.label)["balanced_auroc"] == 1.0
    assert always_no["yes_is_right"] == 56 and always_no["records"] == 137


def test_beating_guessing_needs_both_sets():
    good, weak = {"auroc": 0.7, "ci": {"auroc": [0.6, 0.8]}}, {"auroc": 0.55, "ci": {"auroc": [0.45, 0.65]}}
    below = {"auroc": 0.49, "ci": {"auroc": [0.3, 0.7]}}
    assert idea4.beats_guessing(good, weak, "auroc")
    assert not idea4.beats_guessing(weak, good, "auroc")
    assert not idea4.beats_guessing(good, below, "auroc")
