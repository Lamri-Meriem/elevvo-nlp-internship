"""Where does the change between the two models come from? Written AFTER the scores were seen, so it explains, it does not prove.

    python -m src.explain
"""
import re

import numpy as np

from src.data import RESULTS, load_config, read_json, write_json
from src.metrics import Scorer, draws, interval, same_typography, wilson

SPECIAL = re.compile(r"[@#áãåíñóõúışğćčđłńřśšýžțøöü]")      # used on lower case text. re.I would also match a plain "i"
RUNAWAY = re.compile(r"(\S{1,4}? ?)\1{12,}")                   # the same few characters more than 12 times in a row
SPLIT_APOSTROPHE = re.compile(r"\w ' \w")
CAPITAL = re.compile(r"\b[ÂÇÈÊÎÔŒ]\w*")                      # French capitals that the second model cannot write
MODELS = ("main", "second")


QUOTED = re.compile(r'[“"«][^“”"«»]{3,}[”"»]')
TAG = re.compile(r"\[([a-z]{2})\]")                           # language notes of Global Voices, such as [es]


def quotes_dropped(rows):
    """Sentences with a complete quotation in the source, and no quotation mark at all in the text."""
    base = [r for r in rows if QUOTED.search(r["en"])]
    return {"sentences": len(base)} | {s: sum(not re.search(r"[“”\"«»„]|''", r[s]) for r in base) for s in ("fr", *MODELS)}


def language_tags(rows):
    base = [r for r in rows if TAG.search(r["en"])]
    out = {"sentences": len(base)}
    for s in MODELS:
        kept = [set(TAG.findall(r["en"])) <= set(TAG.findall(r[s])) for r in base]
        other = [bool(set(TAG.findall(r[s])) - set(TAG.findall(r["en"]))) for r in base]
        out[s] = {"kept": sum(kept), "became_another_language": sum(other),
                  "gone_or_rewritten": sum(not k and not o for k, o in zip(kept, other))}
    return out


def compare(rows, cfg, clean=same_typography):
    refs, picks = [clean(r["fr"]) for r in rows], draws(len(rows), 500, cfg["seed"])
    scorers = {m: Scorer([clean(r[m]) for r in rows], refs) for m in MODELS}
    boots, score = {m: s.samples(picks) for m, s in scorers.items()}, {m: s.score() for m, s in scorers.items()}
    return {"sentences": len(rows)} | {k: {
        **{m: round(score[m][k], 2) for m in MODELS}, "second_minus_main": round(score["second"][k] - score["main"][k], 2),
        "interval": [round(x, 2) for x in interval(boots["second"][k] - boots["main"][k])]} for k in ("bleu", "chrf")}


def main():
    cfg, data = load_config(), read_json(RESULTS / "translations.json")
    rows = [r for r in data["rows"] if r["aligned"]]
    special = [bool(SPECIAL.search(r["en"].lower())) for r in rows]
    runaway = {m: [r["id"] for r in rows if RUNAWAY.search(r[m]) and not RUNAWAY.search(r["en"])] for m in MODELS}
    bad = set(runaway["main"]) | set(runaway["second"])
    groups = {"source with @, # or a letter that only the main model can write": [r for r, s in zip(rows, special) if s],
              "all other sentences": [r for r, s in zip(rows, special) if not s],
              "without the runaway outputs": [r for r in rows if r["id"] not in bad]}
    count = lambda test: {s: sum(bool(test(r[s])) for r in rows) for s in ("fr", *MODELS)}
    out = {"note": "Made after the scores were seen. Same typography on both sides. 500 resamples.",
           "groups": {k: compare(v, cfg) for k, v in groups.items()},
           "sentences_with_curly_apostrophe": count(lambda t: "’" in t), "sentences_with_straight_apostrophe": count(lambda t: "'" in t),
           "apostrophe_between_spaces": count(SPLIT_APOSTROPHE.search),
           "runaway_outputs": {m: {"count": len(v), "interval": wilson(len(v), len(rows)), "ids": v,
                                   "longest_output": max(len(r[m]) for r in rows)} for m, v in runaway.items()},
           "quotes_dropped": quotes_dropped(rows), "language_tags": language_tags(rows),
           "french_capital_that_second_cannot_write": count(CAPITAL.search),
           "second_when_main_writes_such_a_capital": [
               {"id": r["id"], "main": CAPITAL.search(r["main"]).group(0), "second_starts": r["second"][:40]}
               for r in rows if CAPITAL.search(r["main"])],
           "mean_words": {s: round(float(np.mean([len(r[s].split()) for r in rows])), 2) for s in ("fr", *MODELS)}}
    write_json(RESULTS / "explain.json", out)
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
