"""Checks on the metrics, using small examples worked out by hand."""
import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.metrics import best_f1_threshold, bootstrap, choose_threshold, evaluate, interval


def test_evaluate_by_hand():
    # flagged: 0.9 (hallucinated), 0.8 (right), 0.7 (hallucinated); missed: 0.2
    m = evaluate([1, 0, 1, 1, 0], [0.9, 0.8, 0.7, 0.2, 0.1], 0.7)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert m["auroc"] == pytest.approx(4 / 6)


def test_flagging_everything_gives_two_thirds_f1():
    m = evaluate([0, 1] * 50, np.zeros(100), 0)
    assert m["recall"] == 1 and m["precision"] == 0.5
    assert m["f1"] == pytest.approx(2 / 3) and m["auroc"] == 0.5


def test_flagging_nothing_gives_zero_not_an_error():
    m = evaluate([0, 1], [0.1, 0.2], 9)
    assert m["precision"] == m["recall"] == m["f1"] == 0


def test_agrees_with_sklearn():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 500), rng.integers(0, 20, 500) / 20
    m, flag = evaluate(y, s, 0.6), s >= 0.6
    assert m["precision"] == pytest.approx(precision_score(y, flag))
    assert m["recall"] == pytest.approx(recall_score(y, flag))
    assert m["f1"] == pytest.approx(f1_score(y, flag))
    assert m["auroc"] == pytest.approx(roc_auc_score(y, s))


def test_threshold_takes_highest_recall_with_enough_precision():
    # cutting at 0.6 gives precision 3/4, cutting at 0.5 gives 3/5
    assert choose_threshold([1, 1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6, 0.5], 0.7) == 0.6


def test_threshold_prefers_precision_when_recall_ties():
    assert choose_threshold([1, 1, 1, 0], [0.9, 0.8, 0.7, 0.6], 0.7) == 0.7


def test_threshold_never_splits_equal_scores():
    # the four 0.5 scores must be flagged together: precision 3/5
    assert choose_threshold([1, 1, 1, 0, 0], [0.9, 0.5, 0.5, 0.5, 0.5], 0.7) == 0.9


def test_threshold_is_none_when_precision_is_out_of_reach():
    assert choose_threshold([0, 1, 0, 1], [1, 1, 1, 1], 0.7) is None


def test_threshold_matches_a_brute_force_search():
    rng = np.random.default_rng(1)
    for _ in range(50):
        y, s = rng.integers(0, 2, 40), rng.integers(0, 10, 40)
        ok = [evaluate(y, s, t)["recall"] for t in set(s) if evaluate(y, s, t)["precision"] >= 0.7]
        t = choose_threshold(y, s, 0.7)
        assert (t is None and not ok) or evaluate(y, s, t)["recall"] == max(ok)


def test_best_f1_threshold():
    assert best_f1_threshold([1, 1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6, 0.5]) == 0.6


def test_bootstrap_surrounds_the_score_and_repeats():
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 200)
    s = y + rng.normal(0, 1, 400)
    groups = np.repeat(np.arange(200), 2)
    a, b = (bootstrap(y, s, 0.5, groups, n=300) for _ in range(2))
    point = evaluate(y, s, 0.5)
    for name in ("precision", "recall", "f1", "balanced_accuracy", "auroc"):
        low, high = interval(a[name])
        assert low < point[name] < high
        assert (a[name] == b[name]).all()
