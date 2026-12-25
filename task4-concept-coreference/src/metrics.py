"""Pairwise scores inside topics, with intervals that resample topics.

A pair is two mentions of the same topic. It is a match when both have the same cluster.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SMALL_WORDS = set("a an and as at based by for from in of on or the to using via with".split())


def words(norm):
    return frozenset(norm.split()) - SMALL_WORDS


class Pairs:
    """All pairs of mentions inside each topic, with their gold answer and wording."""

    def __init__(self, mentions):
        i, j, topic = [], [], []
        self.topics = list(mentions.topic.drop_duplicates())
        place = mentions.groupby("topic", sort=False).indices
        for k, t in enumerate(self.topics):
            a, b = np.triu_indices(len(place[t]), 1)
            i.append(place[t][a]), j.append(place[t][b]), topic.append(np.full(len(a), k))
        self.i, self.j, self.topic = map(np.concatenate, (i, j, topic))
        norm = mentions.norm.to_numpy()
        bags = [words(n) for n in norm]
        differ = norm[self.i] != norm[self.j]
        no_share = np.array([not (bags[a] & bags[b]) for a, b in zip(self.i, self.j)], dtype=bool)
        self.views = {"all": np.ones(len(self.i), bool), "different_wording": differ,
                      "no_shared_word": differ & no_share}
        if "cluster" in mentions:
            self.gold = self.same(mentions.cluster.to_numpy())
            for h in ("hard_10", "hard_20"):
                self.views[h] = mentions[h].to_numpy()[self.i]

    def add_not_in_training(self, mentions, train):
        """Keep the pairs where neither mention has a paper or a text that is also in the training split."""
        seen = (mentions.paper.isin(set(train.paper)) | mentions.norm.isin(set(train.norm))).to_numpy()
        self.views["not_in_training"] = ~seen[self.i] & ~seen[self.j]

    def same(self, labels):
        labels = np.asarray(labels)
        return labels[self.i] == labels[self.j]

    def counts(self, labels, view="all"):
        """One row per topic that has pairs in this view: matches found, false matches, missed matches."""
        pred, keep, n = self.same(labels), self.views[view], len(self.topics)
        count = lambda x: np.bincount(self.topic[x & keep], minlength=n)
        table = np.stack([count(pred & self.gold), count(pred & ~self.gold), count(~pred & self.gold)], axis=1)
        return table[count(keep) > 0]


def prf(tp, fp, fn):
    """Precision, recall and F1. Precision is empty (nan) when nothing was linked."""
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    with np.errstate(divide="ignore", invalid="ignore"):
        p, r, f = tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)
    return p, r, f


def resamples(n_topics, samples=1000, seed=42):
    """How often each topic is drawn in each bootstrap sample. Same seed, same draws."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_topics, np.full(n_topics, 1 / n_topics), size=samples)


def interval(values):
    values = values[~np.isnan(values)]
    return [float(x) for x in np.percentile(values, [2.5, 97.5])] if len(values) else None


def topic_f1(counts):
    """F1 of each topic. A topic with no match to find and none predicted counts as 1."""
    f = prf(*counts.T)[2]
    return np.where(np.isnan(f), 1.0, f)


def summary(counts):
    """Scores over all pairs, the average F1 per topic, and 95% intervals."""
    draws = resamples(len(counts))
    num = lambda x: None if np.isnan(x) else float(x)
    p, r, f = prf(*counts.sum(0))
    boot = prf(*(draws @ counts).T)
    per_topic = topic_f1(counts)
    means = (draws @ per_topic) / draws.sum(1)
    tp, fp, fn = (int(x) for x in counts.sum(0))
    return {"precision": num(p), "recall": num(r), "f1": num(f), "topic_f1": float(per_topic.mean()),
            "precision_ci": interval(boot[0]), "recall_ci": interval(boot[1]), "f1_ci": interval(boot[2]),
            "topic_f1_ci": interval(means), "found": tp, "false": fp, "missed": fn}


def difference(a, b):
    """F1 of a minus F1 of b, on the same resampled topics."""
    draws = resamples(len(a))
    f = lambda c: prf(*c.sum(0))[2]
    gap = prf(*(draws @ a).T)[2] - prf(*(draws @ b).T)[2]
    return {"f1_gain": float(f(a) - f(b)), "ci": interval(gap)}


def conll(mentions, labels, singletons=True):
    """CoNLL F1 (average of MUC, B3 and CEAFe), only to compare with published scores.

    singletons=False leaves out the clusters with one mention, gold and predicted, as the SciCo paper does.
    """
    muc, b3, ceaf = np.zeros(4), np.zeros(4), np.zeros(4)
    d = pd.DataFrame({"topic": mentions.topic.to_numpy(), "g": mentions.cluster.to_numpy(), "p": np.asarray(labels)})
    for _, t in d.groupby("topic"):
        table = pd.crosstab(t.g, t.p).to_numpy().astype(float)
        g, p = table.sum(1), table.sum(0)
        # a cluster with one mention adds nothing to MUC, so MUC is the same with and without them
        muc += [(g - (table > 0).sum(1)).sum(), (g - 1).sum(), (p - (table > 0).sum(0)).sum(), (p - 1).sum()]
        if not singletons:
            table, g, p = table[g > 1][:, p > 1], g[g > 1], p[p > 1]
        b3 += [(table ** 2 / g[:, None]).sum(), g.sum(), (table ** 2 / p).sum(), p.sum()]
        phi = 2 * table / (g[:, None] + p)
        best = phi[linear_sum_assignment(-phi)].sum()
        ceaf += [best, len(g), best, len(p)]

    def f1(x):
        r, p = x[0] / max(x[1], 1), x[2] / max(x[3], 1)
        return 2 * p * r / (p + r) if p + r else 0.0
    parts = {"muc": f1(muc), "b3": f1(b3), "ceafe": f1(ceaf)}
    return {**parts, "conll": float(np.mean(list(parts.values())))}
