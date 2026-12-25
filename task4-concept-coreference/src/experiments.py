"""Compare all systems on validation and choose each threshold there.

    python -m src.experiments         # validation, saved in reports/results/validation.json
    python -m src.experiments NAME .. # only these systems, added to the saved results
    python -m src.experiments mini    # 20 training topics, only to find bugs
"""
import sys
import time

from src.cluster import best_threshold, cut
from src.data import ROOT, load_config, load_split, read_json, write_json
from src.metrics import VIEWS, Pairs, conll, summary
from src.systems import RULES, SIMILARITIES, rule_labels, trees_for

RESULTS = ROOT / "reports" / "results"


def scores(mentions, pairs, labels):
    """Every reported number for one clustering."""
    out = {v: summary(pairs.counts(labels, v)) for v in VIEWS if pairs.views[v].any()}
    return {**out, "conll": conll(mentions, labels), "clusters": len(set(labels))}


def compare(mentions, split, names=None, track=False):
    cfg, pairs, results = load_config(), Pairs(mentions), {}
    for name in names or [*RULES, *SIMILARITIES]:
        start, extra = time.time(), {}
        if name in RULES:
            labels = rule_labels(name, mentions, cfg["seed"])
        else:
            trees = trees_for(name, mentions, split)
            threshold, curve = best_threshold(trees, pairs, cfg["evaluation"]["threshold_step"])
            labels, extra = cut(trees, threshold), {"threshold": threshold, "curve": curve}
        results[name] = {**extra, **scores(mentions, pairs, labels)}
        show(name, results[name])
        if track:
            from src.tracking import log_run
            log_run(name, {"system": name, "split": split, "threshold": extra.get("threshold")},
                    results[name]["all"], time.time() - start)
    return results


def show(name, r):
    pct = lambda x: "  -  " if x is None else f"{x:.3f}"
    a = r["all"]
    print(f"{name:32s} t={r.get('threshold', '-')!s:5s} P {pct(a['precision'])} R {pct(a['recall'])} F1 {pct(a['f1'])} "
          f"topic F1 {a['topic_f1']:.3f} | different wording {pct(r['different_wording']['f1'])} "
          f"no shared word {pct(r['no_shared_word']['f1'])} hard_20 {pct(r['hard_20']['f1'] if 'hard_20' in r else None)} "
          f"CoNLL {r['conll']['conll']:.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["mini"]:
        rows = load_split("train")
        rows = rows[rows.topic.isin(rows.topic.drop_duplicates()[:20])].reset_index(drop=True)
        write_json(ROOT / "data" / "mini" / "validation.json", compare(rows, "mini"))
    else:
        path = RESULTS / "validation.json"
        saved = read_json(path) if path.exists() else {}
        write_json(path, {**saved, **compare(load_split("validation"), "validation", sys.argv[1:], track=True)})
