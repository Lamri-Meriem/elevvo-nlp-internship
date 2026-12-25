"""The single final run on the test set.

    python -m src.final embed      # only makes the vectors of the test mentions, no scores (about an hour)
    python -m src.final rehearse   # the same steps on 20 validation topics, saved in data/, to find bugs early
    python -m src.final test       # once only, after the final choices are committed
"""
import subprocess
import sys
import time

from src.bonus import link_model, run as run_bonus, show as show_bonus
from src.cluster import cut
from src.data import ROOT, load_config, load_relations, load_split, write_json
from src.embed import vectors
from src.errors import error_pairs, examples, table
from src.experiments import scores, show
from src.metrics import Pairs, difference
from src.systems import RULES, SIMILARITIES, final_labels, final_vectors, frozen, rule_labels, trees_for

RESULTS = ROOT / "reports" / "results"


def check_ready():
    """Refuse to run twice, or with choices that are not committed."""
    if (RESULTS / "test.json").exists():
        raise SystemExit("The test set was already used. It is used once only.")
    changed = subprocess.run(["git", "status", "--porcelain", "."], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.strip()
    if changed:
        raise SystemExit(f"Commit the final choices first:\n{changed}")


def cluster_output(mentions, labels):
    """The submitted clusters: for each topic, lists of mentions."""
    out = []
    for topic, g in mentions.assign(label=labels).groupby("topic", sort=False):
        clusters = [[{"mention": int(m.mention), "text": m.text, "paper": m.paper, "tokens": [m.start, m.end]}
                     for m in c.itertuples()] for _, c in g.groupby("label", sort=False)]
        out.append({"topic": int(topic), "clusters": sorted(clusters, key=len, reverse=True)})
    return out


def evaluate(rows, relations, split, folder, track):
    choices, pairs, labels, results = frozen(), Pairs(rows), {}, {}
    pairs.add_not_in_training(rows, load_split("train"))
    for name in [*RULES, *SIMILARITIES, "final", "final_abbreviations"]:
        start = time.time()
        if name in RULES:
            labels[name] = rule_labels(name, rows, load_config()["seed"])
        elif name.startswith("final"):
            labels[name] = final_labels(rows, split, long_forms=name == "final_abbreviations")
        else:
            labels[name] = cut(trees_for(name, rows, split), choices["thresholds"][name])
        results[name] = {**scores(rows, pairs, labels[name]),
                         "threshold": choices[name]["threshold"] if name in choices else choices["thresholds"].get(name)}
        show(name, results[name])
        if track:
            from src.tracking import log_run
            log_run(f"{name}-test", {"system": name, "split": "test"}, results[name]["all"], time.time() - start)
    gaps = {f"{a} minus {b}": {v: difference(pairs.counts(labels[a], v), pairs.counts(labels[b], v))
                               for v in pairs.views if pairs.views[v].any()} for a, b in choices["comparisons"]}
    plain = vectors(rows, split, "general", False)
    controls = {"general": plain, "final": final_vectors(rows, split)}
    links, ranking = choices["bonus"]["links"], choices["bonus"]["control"]
    bonus = run_bonus(rows, labels["final"], relations, plain, controls, link_model(),
                      choices["bonus"]["threshold"], chosen=(links, ranking))
    show_bonus(bonus)
    wrong = error_pairs(rows, labels["final"], relations)
    print(table(wrong))
    write_json(folder / "clusters_test.json", cluster_output(rows, labels["final"]), compact=True)
    write_json(folder / "clusters_exact_test.json", cluster_output(rows, labels["exact"]), compact=True)
    write_json(folder / "errors_test.json", {"counts": table(wrong), "examples": examples(rows, wrong)})
    write_json(folder / "bonus_test.json", bonus)
    write_json(folder / "test.json", {"systems": results, "differences": gaps,
                                      "mentions": len(rows), "topics": int(rows.topic.nunique()), "pairs": len(pairs.i)})


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode == "embed":
        texts = load_split("test")      # without the answers
        final_vectors(texts, "test"), final_vectors(texts, "test", long_forms=True)
        for with_sentence in (False, True):
            for model in ("general", "scientific"):
                vectors(texts, "test", model, with_sentence)
    elif mode == "rehearse":
        rows = load_split("validation")
        rows = rows[rows.topic.isin(rows.topic.drop_duplicates()[:20])].reset_index(drop=True)
        evaluate(rows, load_relations("validation"), "rehearsal", ROOT / "data" / "rehearsal", track=False)
    elif mode == "test":
        check_ready()
        evaluate(load_split("test", final=True), load_relations("test", final=True), "test", RESULTS, track=True)
    else:
        raise SystemExit(__doc__)
