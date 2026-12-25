"""Metrics, the threshold rule and bootstrap uncertainty.

A score is high when the answer looks hallucinated (label 1). An answer is flagged
when score >= threshold.
"""
import numpy as np


def choose_threshold(labels, scores, min_precision):
    """Highest recall with precision >= min_precision. Ties go to higher precision.

    Returns None when no threshold reaches the minimum precision.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    tp = np.cumsum(labels[order] == 1)
    flagged = np.arange(1, len(ranked) + 1)
    last_of_tie = np.append(ranked[1:] != ranked[:-1], True)
    precision, recall = tp / flagged, tp / (labels == 1).sum()
    allowed = np.flatnonzero(last_of_tie & (precision >= min_precision) & (tp > 0))
    if len(allowed) == 0:
        return None
    best = max(allowed, key=lambda i: (recall[i], precision[i]))
    return float(ranked[best])


def best_f1_threshold(labels, scores):
    """Threshold with the highest F1. Reported as a second view only."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    tp = np.cumsum(labels[order] == 1)
    f1 = 2 * tp / (np.arange(1, len(ranked) + 1) + (labels == 1).sum())
    f1[~np.append(ranked[1:] != ranked[:-1], True)] = -1
    return float(ranked[np.argmax(f1)])


def _rates(tp, fp, fn, tn):
    tp, fp, fn, tn = (np.asarray(x, dtype=float) for x in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        balanced = (recall + np.where(tn + fp > 0, tn / (tn + fp), 0.0)) / 2
    return {"precision": precision, "recall": recall, "f1": f1,
            "balanced_accuracy": balanced}


def _auroc(labels, scores, weights):
    """Chance that a hallucinated answer outscores a right one. Ties count half."""
    values, position = np.unique(scores, return_inverse=True)
    pos = np.bincount(position, weights * (labels == 1), len(values))
    neg = np.bincount(position, weights * (labels == 0), len(values))
    below = np.cumsum(neg) - neg
    return float((pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum()))


def evaluate(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    flag = scores >= threshold
    tp, fp = int((flag & (labels == 1)).sum()), int((flag & (labels == 0)).sum())
    fn, tn = int((~flag & (labels == 1)).sum()), int((~flag & (labels == 0)).sum())
    result = {k: float(v) for k, v in _rates(tp, fp, fn, tn).items()}
    result["auroc"] = _auroc(labels, scores, np.ones(len(labels)))
    result.update(tp=tp, fp=fp, fn=fn, tn=tn)
    return result


def bootstrap(labels, scores, threshold, groups, n=1000, seed=42, auroc=None):
    """Metric values on n resamples of whole groups, so linked answers stay together.

    With the same groups and seed, two models get the same resamples, so their
    values can be subtracted to get the uncertainty of a difference. AUROC does not
    depend on the threshold, so values already computed can be passed in.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    ids, index = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), n)
    flag = scores >= threshold
    cells = [np.bincount(index, mask, len(ids)) for mask in (
        flag & (labels == 1), flag & (labels == 0), ~flag & (labels == 1), ~flag & (labels == 0))]
    values = _rates(*[draws @ c for c in cells])
    values["auroc"] = auroc if auroc is not None else np.array([_auroc(labels, scores, d[index]) for d in draws])
    return values


def interval(values):
    """95% interval from bootstrap values."""
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]
