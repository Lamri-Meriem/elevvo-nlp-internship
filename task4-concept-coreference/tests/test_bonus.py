"""Parent-child links and the search task, on examples small enough to check by hand."""
import numpy as np
import pandas as pd

from src.hierarchy import above, choose, cluster_pairs, link_counts, link_scores
from src.navigation import STRATEGIES, report, search


def toy():
    """learning (0) is above deep learning (1), which is above deep learning for vision (2). Cluster 3 is alone."""
    norm = ["learning", "learning", "deep learning", "deep learning", "deep learning vision", "sorting"]
    m = pd.DataFrame({"topic": 7, "norm": norm, "cluster": [0, 0, 1, 1, 2, 3], "paper": list("abcdef")})
    x = np.eye(6)[:, :4] + 0.5
    return m, x / np.linalg.norm(x, axis=1, keepdims=True), {7: [(0, 1), (1, 2)]}


def test_above_follows_links_down_and_survives_a_loop():
    assert above([(0, 1), (1, 2)]) == {0: {1, 2}, 1: {2}}
    assert above([(0, 1), (1, 0)]) == {0: {1}, 1: {0}}


def test_word_rule_finds_the_chain():
    m, x, _ = toy()
    links = choose(link_scores(m, m.cluster, x), 0.5)
    assert links == {7: {0: {1, 2}, 1: {2}}}


def test_link_counts_by_hand():
    m, x, relations = toy()
    perfect = choose(link_scores(m, m.cluster, x), 0.5)
    assert link_counts(m, m.cluster, perfect, relations).tolist() == [[2 * 3 + 2 * 1, 0, 0]]
    assert link_counts(m, m.cluster, {7: {3: {0}}}, relations).tolist() == [[0, 2, 8]]


def test_only_one_direction_is_kept():
    assert choose({7: {(0, 1): 0.9, (1, 0): 0.6}}, 0.5) == {7: {0: {1}}}


def test_search_by_hand():
    m, x, relations = toy()
    links = choose(link_scores(m, m.cluster, x), 0.5)
    table = search(m, m.cluster, links, relations, x)
    start = table[: len(STRATEGIES)]                       # first mention, paper "a", concept "learning"
    same, children, parents, both, cost_children, _ = start
    assert same[3:6].tolist() == [1, 4, 1]                 # opens b; relevant are b, c, d, e
    assert children[3:6].tolist() == [4, 4, 4]
    assert parents[3:6].tolist() == [1, 4, 1]
    assert cost_children[3] == children[3]                 # the control opens as many papers
    r = report(table)
    assert r["+ children"]["recall"] == 1 and r["same cluster"]["recall"] < 1
    assert r["+ parents"]["wide_recall"] > r["same cluster"]["wide_recall"]


def test_one_cluster_topic_has_no_pairs():
    pairs, table, rule = cluster_pairs({0: np.array([0])}, np.array(["a"]), np.ones((1, 2)))
    assert pairs == [] and table.shape == (0, 6) and len(rule) == 0
