"""Test the improvement ideas one at a time on validation (docs/experiments.md, part B).

    python -m src.ideas clean
    python -m src.ideas finetune
    python -m src.ideas mix EPOCH
    python -m src.ideas abbreviations EPOCH COSINE_WEIGHT
    python -m src.ideas new_papers      # after src.freeze: does the gain of idea 2 hold for papers not in training?
"""
import sys
import time

import numpy as np

from src.clean import clean, filler_words
from src.cluster import best_threshold, build_trees, cut
from src.data import ROOT, load_split, normalize, read_json, write_json
from src.embed import FOLDER, encode, load_model, vectors
from src.experiments import scores, show
from src.metrics import Pairs, difference, summary
from src.systems import cosine_similarity, overlap_similarity

SAVED = ROOT / "reports" / "results" / "ideas.json"


def saved_vectors(name, texts, net):
    """Read or make the vectors data/embeddings/<name>.npy. net is a function, so it loads only if needed."""
    path = FOLDER / f"{name}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, encode(net(), texts))
    return np.load(path)


def judge(name, rows, pairs, trees, best_labels, seconds, **info):
    """Choose the threshold, compare with the current best on the same topics, and save."""
    threshold, curve = best_threshold(trees, pairs)
    labels = cut(trees, threshold)
    gain = difference(pairs.counts(labels), pairs.counts(best_labels))
    result = {**info, "threshold": threshold, "seconds": seconds, "gain_over_best": gain,
              "kept": gain["ci"][0] > 0, **scores(rows, pairs, labels)}
    saved = read_json(SAVED) if SAVED.exists() else {}
    write_json(SAVED, {**saved, name: result})
    show(name, result)
    print(f"   gain {gain['f1_gain']:+.3f} [{gain['ci'][0]:+.3f}, {gain['ci'][1]:+.3f}] kept: {result['kept']}")
    from src.tracking import log_run
    log_run(f"idea-{name}", {"idea": name, "threshold": threshold}, {**result["all"], "f1_gain": gain["f1_gain"]}, seconds)
    return labels


def start_labels(rows, pairs):
    """The best system before the loop: general model, mention only, average linkage."""
    trees = build_trees(rows, cosine_similarity(vectors(rows, "validation", "general", False)), "average")
    return cut(trees, best_threshold(trees, pairs)[0])


if __name__ == "__main__":
    rows, start = load_split("validation"), time.time()
    pairs = Pairs(rows)
    if sys.argv[1] == "clean":
        fillers = filler_words(load_split("train"))
        x = saved_vectors("validation_clean", [clean(t, set(fillers)) for t in rows.text], lambda: load_model("general"))
        judge("clean", rows, pairs, build_trees(rows, cosine_similarity(x), "average"), start_labels(rows, pairs),
              time.time() - start, fillers=fillers)
    if sys.argv[1] == "finetune":
        from src.finetune import FOLDER as MODELS, load_finetuned
        best, before, done = None, start_labels(rows, pairs), read_json(MODELS / "log.json")["epochs"]
        for epoch in range(1, len(done) + 1):
            x = saved_vectors(f"validation_finetuned_{epoch}", list(rows.text), lambda: load_finetuned(epoch))
            judge(f"finetune_epoch_{epoch}", rows, pairs, build_trees(rows, cosine_similarity(x), "average"), before,
                  sum(e["seconds"] for e in done[:epoch]), train_loss=done[epoch - 1]["loss"])
    if sys.argv[1] == "mix":
        # one weight for all topics, tried in steps of 0.1
        from src.systems import mixed_similarity
        epoch = int(sys.argv[2])
        x = np.load(FOLDER / f"validation_finetuned_{epoch}.npy")
        only = build_trees(rows, cosine_similarity(x), "average")
        before = cut(only, best_threshold(only, pairs)[0])
        curves = {}
        for weight in np.round(np.arange(0.1, 1, 0.1), 1):
            trees = build_trees(rows, mixed_similarity(rows, x, float(weight)), "average")
            curves[float(weight)] = max(c["f1"] for c in best_threshold(trees, pairs)[1])
        weight = max(curves, key=curves.get)
        judge("mix", rows, pairs, build_trees(rows, mixed_similarity(rows, x, weight), "average"), before,
              time.time() - start, cosine_weight=weight, f1_by_weight={str(k): v for k, v in curves.items()})
    if sys.argv[1] == "abbreviations":
        # the current best, with the abbreviations written out in the input of the model and in the word overlap
        from src.abbrev import dictionaries, expand
        from src.finetune import load_finetuned
        from src.systems import mixed_similarity
        epoch, weight, known = int(sys.argv[2]), float(sys.argv[3]), dictionaries("validation")
        old = build_trees(rows, mixed_similarity(rows, np.load(FOLDER / f"validation_finetuned_{epoch}.npy"), weight), "average")
        texts = [expand(t, known[k]) for t, k in zip(rows.text, rows.topic)]
        x = saved_vectors(f"validation_finetuned_{epoch}_long", texts, lambda: load_finetuned(epoch))
        written_out = rows.assign(norm=[normalize(t) for t in texts])
        before = cut(old, best_threshold(old, pairs)[0])
        after = judge("abbreviations", rows, pairs, build_trees(rows, mixed_similarity(written_out, x, weight), "average"),
                      before, time.time() - start,
                      mentions_changed=int(np.sum(rows.text.to_numpy() != np.array(texts, dtype=object))))
        views = {v: difference(pairs.counts(after, v), pairs.counts(before, v)) for v in pairs.views}
        write_json(SAVED.with_name("idea4_by_view.json"),
                   {"note": "idea 4 minus the best system, exploratory, looked at after the decision", "views": views})
    if sys.argv[1] == "new_papers":
        from src.systems import cosine_similarity, frozen
        choices, view, labels = frozen(), "not_in_training", {}
        pairs.add_not_in_training(rows, load_split("train"))
        for name, file, t in (("general_mention_average", "general_mention", choices["thresholds"]["general_mention_average"]),
                              ("final", f"finetuned_{choices['final']['epoch']}", choices["final"]["threshold"])):
            labels[name] = cut(build_trees(rows, cosine_similarity(np.load(FOLDER / f"validation_{file}.npy")), "average"), t)
        out = {n: summary(pairs.counts(x, view)) for n, x in labels.items()}
        out["difference"] = difference(pairs.counts(labels["final"], view), pairs.counts(labels["general_mention_average"], view))
        out["share_of_pairs"] = float(pairs.views[view].mean())
        write_json(SAVED.with_name("validation_not_in_training.json"), out)
        print(out["difference"], out["share_of_pairs"], {n: round(out[n]["f1"], 3) for n in labels})
