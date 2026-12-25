"""Results on every view, review cost and paired differences."""
import numpy as np

from src.metrics import bootstrap, evaluate, interval
from src.v2.data import CONFIG

VIEWS = {"all": None, "hard": "hard", "copied": "hard_copied", "yes_no": "hard_yes_no",
         "similar_length": "similar_length"}
COSTS = [CONFIG["miss_cost"], *CONFIG["miss_cost_for_information"]]


def review_cost(fp, fn, miss_cost):
    return fp + miss_cost * fn


def resampled_counts(labels, scores, threshold, groups, n, seed):
    """False alarms and misses on the same re-draws as src.metrics.bootstrap."""
    ids, index = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), n)
    flag = np.asarray(scores) >= threshold
    return (draws @ np.bincount(index, flag & (labels == 0), len(ids)),
            draws @ np.bincount(index, ~flag & (labels == 1), len(ids)))


class Results:
    """Metrics of each model on one set of rows, kept so that pairs can be compared."""

    def __init__(self, rows, views=VIEWS):
        self.rows, self.views, self.saved, self.auroc = rows, views, {}, {}

    def add(self, name, scores, threshold):
        """Without a threshold (None) only AUROC is meaningful, so only that is kept."""
        n, seed = CONFIG["bootstrap_samples"], CONFIG["seed"]
        for view, column in self.views.items():
            keep = self.rows[column].to_numpy() if column else np.ones(len(self.rows), bool)
            y, s = self.rows.label.to_numpy()[keep], np.asarray(scores, float)[keep]
            g, t = self.rows.group_id.to_numpy()[keep], 0.5 if threshold is None else threshold
            point = evaluate(y, s, t)
            key = (view, s.tobytes())
            draws = bootstrap(y, s, t, g, n, seed, self.auroc.get(key))
            self.auroc[key] = draws["auroc"]
            fp, fn = resampled_counts(y, s, t, g, n, seed)
            for c in COSTS:
                point[f"cost{c}"] = review_cost(point["fp"], point["fn"], c)
                draws[f"cost{c}"] = review_cost(fp, fn, c)
            if threshold is None:
                point, draws = {"auroc": point["auroc"]}, {"auroc": draws["auroc"]}
            self.saved[name, view] = (point, draws, int(keep.sum()) // 2)

    def table(self, name):
        return {view: {**point, "ci": {k: interval(v) for k, v in draws.items()}, "records": n}
                for view in self.views for point, draws, n in [self.saved[name, view]]}

    def difference(self, first, second, view, metric):
        """First minus second, with a 95% interval from shared re-draws. None when a
        model has no threshold, because it cannot reach the precision minimum."""
        (p1, d1, _), (p2, d2, _) = self.saved[first, view], self.saved[second, view]
        if metric not in p1 or metric not in p2:
            return None
        return {"difference": float(p1[metric] - p2[metric]), "ci": interval(d1[metric] - d2[metric])}


def clearly_lower(d):
    return d is not None and d["ci"][1] < 0


def clearly_higher(d):
    return d is not None and d["ci"][0] > 0
