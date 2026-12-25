"""Checks on the wrong-evidence test."""
import numpy as np
import pytest

from src.v2.data import load_dev
from src.v2.wrong_evidence import SWAPS, cases, claims, compare, verdict


@pytest.fixture(scope="module")
def rows():
    return claims()


def test_same_hard_cases_as_idea_4(rows):
    counts = rows[rows.swap == 0].groupby(["split", "check"]).record_id.nunique().to_dict()
    assert counts == {("train", "copied"): 35, ("train", "short"): 137,
                      ("validation", "copied"): 19, ("validation", "short"): 49}
    assert len(rows) == 480 * SWAPS and rows.claim_id.is_unique


def test_evidence_is_from_an_unlinked_record_of_the_same_split(rows):
    for split in ("train", "validation"):
        groups = load_dev(split).groupby("evidence").group_id.agg(set)
        part = rows[rows.split == split]
        assert all(g not in groups[e] for g, e in zip(part.group_id, part.evidence))


def test_only_the_evidence_changes(rows):
    first = cases()
    for k in range(SWAPS):
        part = rows[rows.swap == k].reset_index(drop=True)
        assert (part.claim == first.claim).all() and (part.evidence != first.evidence).all()
        assert (part.groupby(["check", "record_id"]).evidence.nunique() == 1).all()


def test_perfect_then_useless_scores():
    part = cases().query("split == 'train' and check == 'short'").reset_index(drop=True)
    r = compare(part, part.label.to_numpy(float), np.zeros((SWAPS, len(part))), True)
    assert r["right_evidence"]["value"] == 1 and r["wrong_evidence"]["value"] == 0.5
    assert r["fall"] == {"value": 0.5, "ci": [0.5, 0.5]}


def test_verdict_follows_the_plan():
    make = lambda fall, low, wrong, ci: {"fall": {"value": fall, "ci": [low, 1]},
                                         "wrong_evidence": {"value": wrong, "ci": ci}}
    good = make(0.2, 0.1, 0.5, [0.45, 0.55])
    assert verdict(good, good) == "supported"
    assert verdict(make(0.1, 0.05, 0.6, [0.55, 0.65]), good) == "partly supported"
    assert verdict(good, make(-0.1, -0.2, 0.6, [0.5, 0.7])) == "partly supported"
    assert verdict(make(0.1, -0.01, 0.5, [0.45, 0.55]), good) == "not supported"
