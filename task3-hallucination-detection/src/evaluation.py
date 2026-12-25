"""Scores every model on the same views, with thresholds chosen on validation."""
import json

import pandas as pd

from src.data import ROOT, SPLIT_FILE, is_copied, load_config
from src.metrics import best_f1_threshold, bootstrap, choose_threshold, evaluate, interval

# view name: (column that selects records, column holding the scored answer)
VIEWS = {
    "full": (None, "answer"),
    "similar_length": ("similar_length", "answer"),
    "similar_length_no_stop": ("similar_length", "answer_no_stop"),
    "same_length": ("same_length", "answer"),
    "same_length_no_stop": ("same_length", "answer_no_stop"),
    # docs/decisions.md, decision 12: copying cannot separate these answers
    "equal_copying": ("equal_copying", "answer"),
    "equal_copying_neither": ("neither_copied", "answer"),
    "equal_copying_both": ("both_copied", "answer"),
}


def load_split(name):
    rows = pd.read_parquet(SPLIT_FILE)
    rows = rows[rows.split == name].reset_index(drop=True)
    copied = pd.Series(is_copied(rows.answer, rows.evidence)).groupby(rows.record_id)
    rows["both_copied"] = copied.transform("all")
    rows["neither_copied"] = ~copied.transform("any")
    rows["equal_copying"] = rows.both_copied | rows.neither_copied
    return rows


def score_rows(score, rows):
    """Score both versions of every answer. `score(rows, answer_column)` -> array."""
    return pd.DataFrame({
        "record_id": rows.record_id, "label": rows.label,
        "answer": score(rows, "answer"), "answer_no_stop": score(rows, "answer_no_stop")})


def save_scores(scores, split, model):
    path = ROOT / "data" / "scores" / split / f"{model}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(path, index=False)


def load_scores(split, model):
    return pd.read_parquet(ROOT / "data" / "scores" / split / f"{model}.parquet")


def pick_thresholds(rows, scores):
    """Both thresholds come from the full view of validation, never from test."""
    if set(rows.split) != {"validation"}:
        raise ValueError("thresholds may only be chosen on validation")
    minimum = load_config()["evaluation"]["min_precision"]
    return {"rule": choose_threshold(rows.label, scores.answer, minimum),
            "best_f1": best_f1_threshold(rows.label, scores.answer)}


def view(rows, scores, name):
    """Return labels, scores and groups for one view."""
    if not (rows.record_id.equals(scores.record_id) and rows.label.equals(scores.label)):
        raise ValueError("scores are not in the same order as the rows")
    subset, column = VIEWS[name]
    keep = rows[subset] if subset else pd.Series(True, index=rows.index)
    return rows.label[keep].to_numpy(), scores[column][keep].to_numpy(), rows.group_id[keep].to_numpy()


def report(rows, scores, thresholds):
    """Metrics with 95% intervals for every threshold and view."""
    cfg = load_config()
    result, auroc = {"thresholds": thresholds}, {}
    for kind, threshold in thresholds.items():
        if threshold is None:
            result[kind] = None
            continue
        result[kind] = {}
        for name in VIEWS:
            labels, values, groups = view(rows, scores, name)
            if not len(labels):  # no such records in this split
                result[kind][name] = None
                continue
            metrics = evaluate(labels, values, threshold)
            samples = bootstrap(labels, values, threshold, groups,
                                cfg["evaluation"]["bootstrap_samples"], cfg["seed"],
                                auroc.get(name))
            auroc[name] = samples["auroc"]
            metrics["ci"] = {k: interval(v) for k, v in samples.items()}
            metrics["records"] = len(labels) // 2
            result[kind][name] = metrics
    return result


def save_results(results, name):
    """Add results to reports/results/<name>.json, which is committed."""
    path = ROOT / "reports" / "results" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **results}, indent=1, default=float))


def headline(result):
    """Flat metrics for the run log."""
    flat = {f"threshold_{k}": v for k, v in result["thresholds"].items() if v is not None}
    for kind in ("rule", "best_f1"):
        for name, m in (result[kind] or {}).items():
            flat.update({f"{kind}/{name}/{k}": m[k] for k in
                         ("precision", "recall", "f1", "balanced_accuracy", "auroc") if m})
    return flat


def show(results):
    for kind in ("rule", "best_f1"):
        print(f"\n== threshold: {kind}")
        for model, r in results.items():
            for name, m in (r[kind] or {"(none reaches the minimum precision)": None}).items():
                if m is None:
                    print(f"{model:22} {name:23} no result")
                    continue
                low, high = m["ci"]["auroc"]
                print(f"{model:22} {name:23} P {m['precision']:.3f} R {m['recall']:.3f} "
                      f"F1 {m['f1']:.3f} BA {m['balanced_accuracy']:.3f} "
                      f"AUROC {m['auroc']:.3f} [{low:.3f}, {high:.3f}]")


def main():
    """Rebuild the validation results of every model from its saved scores."""
    rows = load_split("validation")
    old = json.loads((ROOT / "reports" / "results" / "validation.json").read_text())
    results = {}
    for model, before in old.items():
        scores = load_scores("validation", model)
        thresholds = pick_thresholds(rows, scores)
        if thresholds != before["thresholds"]:
            raise ValueError(f"{model}: thresholds changed")
        results[model] = {**report(rows, scores, thresholds), "seconds": before["seconds"]}
    save_results(results, "validation")
    show(results)


if __name__ == "__main__":
    main()
