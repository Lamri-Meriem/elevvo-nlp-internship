"""Paired differences between systems on validation: same topics, 95% intervals.

    python -m src.compare     # saved in reports/results/validation_differences.json
"""
from src.cluster import cut
from src.data import ROOT, load_split, read_json, write_json
from src.metrics import Pairs, difference
from src.systems import EMBEDDINGS, rule_labels, trees_for

QUESTIONS = {
    "average linkage minus connected components": [(f"{m}_{g}_average", f"{m}_{g}_connected")
                                                   for m in ("general", "scientific") for g in ("mention", "sentence")],
    "general model minus SPECTER": [(f"general_{g}_average", f"scientific_{g}_average") for g in ("mention", "sentence")],
    "mention only minus mention with its sentence": [(f"{m}_mention_average", f"{m}_sentence_average")
                                                     for m in ("general", "scientific")],
    "best embedding minus words": [("general_mention_average", n) for n in ("exact", "edit_distance", "word_overlap")],
}

if __name__ == "__main__":
    folder = ROOT / "reports" / "results"
    rows, saved = load_split("validation"), read_json(folder / "validation.json")
    pairs = Pairs(rows)
    names = [*EMBEDDINGS, "edit_distance", "word_overlap"]
    counts = {n: pairs.counts(cut(trees_for(n, rows, "validation"), saved[n]["threshold"])) for n in names}
    counts["exact"] = pairs.counts(rule_labels("exact", rows))
    out = {q: {f"{a} minus {b}": difference(counts[a], counts[b]) for a, b in asked} for q, asked in QUESTIONS.items()}
    write_json(folder / "validation_differences.json", out)
    for q, r in out.items():
        print(q)
        for k, v in r.items():
            print(f"   {k:62s} {v['f1_gain']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
