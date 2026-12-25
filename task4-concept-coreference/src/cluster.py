"""Turn similarities into clusters, one topic at a time.

connected: link every pair at or above the threshold, then each connected group is a cluster.
average:   merge the two closest groups while their average similarity is at or above the threshold.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

# Cutting a single-linkage tree gives exactly the connected components.
METHODS = {"connected": "single", "average": "average"}


def build_trees(mentions, similarity, method):
    """One merge tree per topic. similarity(rows) gives the matrix for these row numbers."""
    trees = []
    for rows in mentions.groupby("topic", sort=False).indices.values():
        distance = np.clip(1 - np.asarray(similarity(rows), dtype=float), 0, None)
        distance = (distance + distance.T) / 2
        np.fill_diagonal(distance, 0)
        trees.append((rows, linkage(squareform(distance, checks=False), METHODS[method])))
    return trees


def cut(trees, threshold):
    """Cluster labels for all mentions. Labels are different in each topic."""
    labels = np.empty(sum(len(rows) for rows, _ in trees), dtype=int)
    last = 0
    for rows, tree in trees:
        labels[rows] = fcluster(tree, 1 - threshold + 1e-9, "distance") + last
        last = labels[rows].max()
    return labels


def group_labels(mentions, keys):
    """Same label when the topic and the key are the same."""
    return mentions.assign(key=keys).groupby(["topic", "key"], sort=False).ngroup().to_numpy()


def best_threshold(trees, pairs, step=0.01):
    """The threshold with the best pairwise F1 over all pairs, and the whole curve."""
    from src.metrics import prf
    grid = np.round(np.arange(0, 1 + step / 2, step), 4)
    curve = [tuple(float(np.nan_to_num(x)) for x in prf(*pairs.counts(cut(trees, t)).sum(0))) for t in grid]
    best = int(np.argmax([c[2] for c in curve]))
    return float(grid[best]), [{"threshold": float(t), "precision": p, "recall": r, "f1": f}
                               for t, (p, r, f) in zip(grid, curve)]
