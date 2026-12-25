"""Missed matches and false merges, counted by wording and by gold relation, with examples to read.

    python -m src.errors SYSTEM     # validation, saved in reports/results/errors_validation.json
"""
import sys

import numpy as np

from src.cluster import cut
from src.data import ROOT, load_relations, load_split, read_json, write_json
from src.hierarchy import above
from src.metrics import Pairs, words
from src.systems import trees_for


def wording(a, b):
    if a == b:
        return "same text"
    a, b = words(a), words(b)
    if a <= b or b <= a:
        return "one contains the other"
    return "some shared words" if a & b else "no shared word"


def relation_of(a, b, below):
    """How two different gold concepts are related, directly or through other concepts.

    "same parent" means that both are somewhere below a third concept.
    """
    if b in below.get(a, ()) or a in below.get(b, ()):
        return "parent and child"
    if any(a in kids and b in kids for kids in below.values()):
        return "same parent"
    return "not linked"


def error_pairs(mentions, labels, relations):
    """Every wrong pair, as (kind, row, row, wording, gold relation)."""
    pairs = Pairs(mentions)
    pred, norm, gold = pairs.same(labels), mentions.norm.to_numpy(), mentions.cluster.to_numpy()
    topic = mentions.topic.to_numpy()
    below = {t: above(r) for t, r in relations.items()}
    out = []
    for k in np.flatnonzero(pred != pairs.gold):
        i, j = int(pairs.i[k]), int(pairs.j[k])
        missed = bool(pairs.gold[k])
        out.append(("missed" if missed else "false", i, j, wording(norm[i], norm[j]),
                    "same concept" if missed else relation_of(gold[i], gold[j], below[topic[i]])))
    return out


def table(errors):
    """Counts of each kind of error by wording, and of false merges by gold relation."""
    count = lambda kind, place: {v: sum(e[0] == kind and e[place] == v for e in errors)
                                 for v in dict.fromkeys(e[place] for e in errors if e[0] == kind)}
    return {"missed_by_wording": count("missed", 3), "false_by_wording": count("false", 3),
            "false_by_relation": count("false", 4)}


def examples(mentions, errors, per_kind=4, seed=42):
    """Random examples of each kind, at most one per topic and kind, so big topics do not fill the list."""
    rng, out = np.random.default_rng(seed), []
    order = [errors[i] for i in rng.permutation(len(errors))]
    for kind, place in (("missed", 3), ("false", 4)):
        for value in dict.fromkeys(e[place] for e in errors if e[0] == kind):
            topics = set()
            for e in order:
                t = int(mentions.topic[e[1]])
                if e[0] == kind and e[place] == value and t not in topics and len(topics) < per_kind:
                    topics.add(t)
                    side = lambda r: {"text": mentions.text[r], "sentence": mentions.sentence[r],
                                      "paper": mentions.paper[r], "mention": int(mentions.mention[r])}
                    out.append({"error": kind, "topic": t, "wording": e[3], "gold_relation": e[4],
                                "a": side(e[1]), "b": side(e[2])})
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    rows = load_split("validation")
    threshold = read_json(ROOT / "reports" / "results" / "validation.json")[name]["threshold"]
    wrong = error_pairs(rows, cut(trees_for(name, rows, "validation"), threshold), load_relations("validation"))
    result = {"system": name, "threshold": threshold, "counts": table(wrong), "examples": examples(rows, wrong)}
    write_json(ROOT / "reports" / "results" / "errors_validation.json", result)
    print(result["counts"])
    for e in result["examples"]:
        print(f"\n[{e['error']}] {e['wording']} / {e['gold_relation']} (topic {e['topic']})")
        for s in "ab":
            print(f"   {e[s]['text']!r}: {e[s]['sentence'][:260]}")
