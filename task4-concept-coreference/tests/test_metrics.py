"""Hand-computed checks for the scores and the clustering."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering

from src.cluster import best_threshold, build_trees, cut, group_labels
from src.metrics import Pairs, conll, difference, prf, resamples, summary, topic_f1


def toy():
    """Topic 1: {a, a, b} and {c}. Topic 2: {a, d}."""
    m = pd.DataFrame({"topic": [1, 1, 1, 1, 2, 2], "norm": ["deep net", "deep net", "neural net", "tree", "deep net", "forest"],
                      "cluster": [0, 0, 0, 1, 0, 0]})
    return m.assign(hard_10=m.topic == 2, hard_20=m.topic == 2)


def test_pairs_stay_inside_a_topic():
    m = toy()
    p = Pairs(m)
    assert len(p.i) == 6 + 1
    assert (m.topic.to_numpy()[p.i] == m.topic.to_numpy()[p.j]).all()


def test_counts_by_hand():
    m, p = toy(), Pairs(toy())
    assert p.counts(group_labels(m, m.norm)).tolist() == [[1, 0, 2], [0, 0, 1]]      # exact string
    assert p.counts(np.arange(6)).tolist() == [[0, 0, 3], [0, 0, 1]]                  # all alone
    assert p.counts(group_labels(m, 0)).tolist() == [[3, 3, 0], [1, 0, 0]]            # all together
    assert p.counts(group_labels(m, 0), "different_wording").tolist() == [[2, 3, 0], [1, 0, 0]]
    assert p.counts(group_labels(m, 0), "no_shared_word").tolist() == [[0, 3, 0], [1, 0, 0]]
    assert p.counts(group_labels(m, 0), "hard_10").tolist() == [[1, 0, 0]]


def test_pairs_not_in_training_by_hand():
    m, train = toy().assign(paper=list("abcdef")), pd.DataFrame({"paper": ["b"], "norm": ["tree"]})
    p = Pairs(m)
    p.add_not_in_training(m, train)       # mentions 1 (its paper) and 3 (its text) are out
    assert list(zip(p.i[p.views["not_in_training"]], p.j[p.views["not_in_training"]])) == [(0, 2), (4, 5)]


def test_scores_by_hand():
    p, r, f = prf(3, 1, 3)
    assert (p, r) == (0.75, 0.5) and f == pytest.approx(0.6)
    assert np.isnan(prf(0, 0, 4)[0]) and prf(0, 0, 4)[2] == 0
    assert topic_f1(np.array([[1, 0, 2], [0, 0, 0]])).tolist() == [0.5, 1.0]


def test_interval_and_difference():
    counts = np.array([[5, 1, 1], [2, 2, 0], [8, 0, 4]])
    assert (resamples(3).sum(1) == 3).all()
    s = summary(counts)
    assert s["f1_ci"][0] <= s["f1"] <= s["f1_ci"][1]
    assert difference(counts, counts) == {"f1_gain": 0.0, "ci": [0.0, 0.0]}


def test_conll_perfect_and_known_value():
    m = toy()
    assert conll(m, group_labels(m, m.cluster))["conll"] == pytest.approx(1)
    # MUC paper style example: gold {1,2,3,4}, predicted {1,2},{3,4}: MUC R 2/3, P 1; B3 R 1/2, P 1
    one = pd.DataFrame({"topic": 0, "cluster": [0] * 4}, index=range(4))
    c = conll(one, [0, 0, 1, 1])
    assert c["muc"] == pytest.approx(0.8) and c["b3"] == pytest.approx(2 / 3)
    assert c["ceafe"] == pytest.approx(2 * (2 / 3) * (1 / 3) / (2 / 3 + 1 / 3))


def test_conll_without_single_mentions_by_hand():
    # gold {1,2,3},{4} and predicted {1,2},{3,4}: only the gold cluster {4} is left out
    m = pd.DataFrame({"topic": 0, "cluster": [0, 0, 0, 1]}, index=range(4))
    c = conll(m, [0, 0, 1, 1], singletons=False)
    recall, precision = (2 / 3 + 2 / 3 + 1 / 3) / 3, (1 + 1 + 1 / 2 + 0) / 4
    assert c["b3"] == pytest.approx(2 * precision * recall / (precision + recall))
    assert c["muc"] == conll(m, [0, 0, 1, 1])["muc"]
    assert c["ceafe"] == pytest.approx(2 * 0.8 * 0.4 / (0.8 + 0.4))      # {1,2,3} with {1,2}: 4/5, over 1 and 2 clusters


def same_partition(a, b):
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


def test_clustering_matches_other_implementations():
    rng = np.random.default_rng(0)
    m = pd.DataFrame({"topic": [0] * 30})
    x = rng.normal(size=(30, 4))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = x @ x.T
    for t in (0.3, 0.6, 0.9):
        ours = cut(build_trees(m, lambda rows: sim[np.ix_(rows, rows)], "connected"), t)
        assert same_partition(ours, connected_components(sim >= t)[1])
        ours = cut(build_trees(m, lambda rows: sim[np.ix_(rows, rows)], "average"), t)
        sk = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=1 - t).fit_predict(1 - sim)
        assert same_partition(ours, sk)


def test_a_chain_joins_only_with_connected_components():
    sim = np.array([[1, .8, .1], [.8, 1, .8], [.1, .8, 1]])
    m = pd.DataFrame({"topic": [0] * 3})
    count = lambda method: len(set(cut(build_trees(m, lambda r: sim[np.ix_(r, r)], method), 0.7)))
    assert count("connected") == 1 and count("average") == 2


def test_labels_never_cross_topics():
    m = pd.DataFrame({"topic": [0, 0, 1, 1]})
    labels = cut(build_trees(m, lambda r: np.ones((2, 2)), "average"), 0.5)
    assert labels[0] == labels[1] != labels[2] == labels[3]


def test_best_threshold_finds_the_perfect_cut():
    m = toy()
    same = (m.cluster.to_numpy()[:, None] == m.cluster.to_numpy()) * 0.6 + 0.2
    t, curve = best_threshold(build_trees(m, lambda r: same[np.ix_(r, r)], "average"), Pairs(m))
    assert max(c["f1"] for c in curve) == 1 and 0.2 < t <= 0.8
