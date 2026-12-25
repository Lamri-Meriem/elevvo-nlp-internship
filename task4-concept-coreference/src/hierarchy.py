"""Bonus, part 1: predict which clusters are above others (parent, grandparent, ...)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics import words

FEATURES = ["similarity", "parent words in child", "child words in parent", "parent is shorter",
            "parent is more central", "parent is bigger"]


def above(links):
    """{cluster: every cluster below it}, following the links down."""
    children = {}
    for p, c in links:
        children.setdefault(p, set()).add(c)

    def below(c, seen):
        for k in children.get(c, ()):
            if k not in seen:
                seen.add(k)
                below(k, seen)
        return seen
    return {p: below(p, set()) - {p} for p in children}


def cluster_pairs(rows_by_cluster, norm, x):
    """Features of every ordered pair (possible parent, possible child) of one topic."""
    names = list(rows_by_cluster)
    if len(names) < 2:
        return [], np.empty((0, len(FEATURES))), np.empty(0, bool)
    bags = {c: [words(norm[i]) for i in rows] for c, rows in rows_by_cluster.items()}
    center = {c: x[rows].mean(0) for c, rows in rows_by_cluster.items()}
    everything = x[np.concatenate(list(rows_by_cluster.values()))].mean(0)
    share = {(a, b): np.mean([len(u & v) / max(len(u), 1) for u in bags[a] for v in bags[b]])
             for a in names for b in names if a != b}
    length = {c: np.mean([len(b) for b in bags[c]]) for c in names}
    central = {c: float(center[c] @ everything) for c in names}
    union = {c: set().union(*bags[c]) for c in names}
    core = {c: frozenset.intersection(*bags[c]) for c in names}
    pairs = [(a, b) for a in names for b in names if a != b]
    table = [[float(center[a] @ center[b]), share[a, b], share[b, a], length[b] - length[a],
              central[a] - central[b], np.log(len(bags[a]) / len(bags[b]))] for a, b in pairs]
    # the word rule: the words all parent mentions share are inside every child mention, which adds more
    rule = [bool(core[a]) and core[a] < core[b] and not core[b] <= union[a] for a, b in pairs]
    return pairs, np.array(table), np.array(rule)


def topic_clusters(mentions, labels):
    """For each topic: {cluster: row numbers}."""
    labels = np.asarray(labels)
    for topic, rows in mentions.groupby("topic", sort=False).indices.items():
        yield topic, {c: rows[labels[rows] == c] for c in np.unique(labels[rows])}


def train(mentions, relations, x):
    """Logistic regression on the gold clusters of the training split."""
    norm, tables, answers = mentions.norm.to_numpy(), [], []
    for topic, clusters in topic_clusters(mentions, mentions.cluster):
        pairs, table, _ = cluster_pairs(clusters, norm, x)
        below = above(relations[topic])
        tables.append(table)
        answers += [b in below.get(a, ()) for a, b in pairs]
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(np.concatenate(tables), answers)


def link_scores(mentions, labels, x, model=None):
    """{topic: {(parent, child): score}}. The word rule gives 1 or 0, the model a probability."""
    norm, out = mentions.norm.to_numpy(), {}
    for topic, clusters in topic_clusters(mentions, labels):
        pairs, table, rule = cluster_pairs(clusters, norm, x)
        if not pairs:
            out[topic] = {}
            continue
        score = rule.astype(float) if model is None else model.predict_proba(table)[:, 1]
        out[topic] = {p: float(s) for p, s in zip(pairs, score)}
    return out


def choose(scores, threshold):
    """{topic: {parent: set of children}}. Only the stronger direction of a pair is kept."""
    links = {}
    for topic, s in scores.items():
        links[topic] = {}
        for (a, b), v in s.items():
            if v >= threshold and v > s[b, a]:
                links[topic].setdefault(a, set()).add(b)
    return links


def link_counts(mentions, labels, links, relations):
    """Per topic, over pairs of mentions: right links, wrong links, missed links."""
    labels, gold_labels, out = np.asarray(labels), mentions.cluster.to_numpy(), []
    for topic, rows in mentions.groupby("topic", sort=False).indices.items():
        below, kids = above(relations[topic]), links[topic]
        g = np.array([[b in below.get(a, ()) for b in gold_labels[rows]] for a in gold_labels[rows]])
        p = np.array([[b in kids.get(a, ()) for b in labels[rows]] for a in labels[rows]])
        out.append([(g & p).sum(), (~g & p).sum(), (g & ~p).sum()])
    return np.array(out)
