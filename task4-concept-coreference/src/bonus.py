"""Bonus on validation: choose how links are predicted, then run the search task.

    python -m src.bonus
"""
import numpy as np

from src.data import ROOT, load_relations, load_split, write_json
from src.embed import vectors
from src.hierarchy import FEATURES, above, choose, link_counts, link_scores, train
from src.metrics import difference, summary
from src.navigation import report, search

OUT = ROOT / "reports" / "results" / "bonus_validation.json"


def link_model():
    """Trained on the training split, with the vectors of the general model as downloaded."""
    rows = load_split("train")
    return train(rows, load_relations("train"), vectors(rows, "train", "general", False))


def best_link_threshold(rows, labels, scores, relations):
    """The probability with the best F1 over pairs of mentions."""
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    f1 = [summary(link_counts(rows, labels, choose(scores, t), relations))["f1"] or 0 for t in grid]
    return float(grid[int(np.argmax(f1))])


def run(rows, labels, relations, plain, controls, model, threshold, chosen=None):
    """Score both ways of predicting links, then the search task with each one and each control ranking."""
    links = {"word rule": choose(link_scores(rows, labels, plain), 0.5),
             "trained": choose(link_scores(rows, labels, plain, model), threshold)}
    counts = {k: link_counts(rows, labels, v, relations) for k, v in links.items()}
    out = {"threshold": threshold, "links": {k: summary(c) for k, c in counts.items()},
           "trained_minus_word_rule": difference(counts["trained"], counts["word rule"])}
    for name, how in links.items():
        for ranking, x in controls.items():
            if chosen and (name, ranking) != tuple(chosen):
                continue
            table = search(rows, labels, how, relations, x)
            out[f"search, {name} links, control by {ranking} model"] = {
                "all starts": report(table), "starts with something below": report(table, only_parents=True)}
    # A ceiling, not a result: the dataset's own clusters and links also define what is relevant.
    perfect = {t: above(r) for t, r in relations.items()}
    out["ceiling, the dataset's own clusters and links"] = {
        "starts with something below": report(search(rows, rows.cluster, perfect, relations, plain), only_parents=True)}
    return out


def show(out):
    for k, v in out["links"].items():
        print(f"links, {k}: P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}")
    for k, v in out.items():
        if k.startswith(("search", "ceiling")):
            for start, r in v.items():
                print(f"\n{k} | {start}")
                for s, a in r.items():
                    if s != "differences":
                        print(f"  {s:34s} recall {a['recall']:.3f} opened {a['papers_opened']:5.2f} useful {a['useful']:.3f} "
                              f"| wide recall {a['wide_recall']:.3f} useful {a['wide_useful']:.3f}")
                for s, a in r["differences"].items():
                    print(f"  {s:50s} {a['recall']['gain']:+.3f} {np.round(a['recall']['ci'], 3)} wide {a['wide_recall']['gain']:+.3f}")


if __name__ == "__main__":
    from src.systems import final_labels, final_vectors
    rows, relations = load_split("validation"), load_relations("validation")
    labels, plain = final_labels(rows, "validation"), vectors(rows, "validation", "general", False)
    model = link_model()
    weights = dict(zip(FEATURES, model[-1].coef_[0].round(3).tolist()))
    threshold = best_link_threshold(rows, labels, link_scores(rows, labels, plain, model), relations)
    out = run(rows, labels, relations, plain, {"general": plain, "final": final_vectors(rows, "validation")}, model, threshold)
    # the links with the better F1, and the control ranking that finds more (the harder one to beat)
    links = max(out["links"], key=lambda k: out["links"][k]["f1"])
    found = {r: out[f"search, {links} links, control by {r} model"]["starts with something below"]
             ["similar, same cost as + children"]["recall"] for r in ("general", "final")}
    chosen = {"links": links, "threshold": threshold, "control": max(found, key=found.get)}
    write_json(OUT, {"chosen": chosen, "feature_weights": weights, **out})
    print(weights, chosen)
    show(out)
