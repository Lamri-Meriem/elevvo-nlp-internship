"""Where does the change between the two models come from? Written AFTER the scores were seen, so it explains, it does not prove.

    python -m src.explain
"""
import re
from collections import Counter

import numpy as np
from sacrebleu.metrics import BLEU

from src.checks import dropped_characters, special
from src.data import RESULTS, load_config, read_json, write_json
from src.metrics import Scorer, draws, interval, same_typography, wilson

SPECIAL = re.compile(r"[@#áãåíñóõúışğćčđłńřśšýžțøöü]")      # used on lower case text. re.I would also match a plain "i"
RUNAWAY = re.compile(r"(\S{1,4}? ?)\1{12,}")                   # the same few characters more than 12 times in a row
SPLIT_APOSTROPHE = re.compile(r"\w ' \w")
CAPITAL = re.compile(r"\b[ÂÇÈÊÎÔŒ]\w*")                      # French capitals that the second model cannot write
MODELS = ("main", "second")
UNWRITABLE = "@#ÁÍáãíñóöúăćğıńşšŽ"      # every @, # and Latin letter of the scored sources that is not in the second model's vocabulary
LANGUAGES = {"es": ["espagnol"], "ru": ["russe"], "fr": ["français"], "pt": ["portugais"], "ja": ["japonais"], "zh": ["chinois"],
             "ko": ["coréen"], "en": ["anglais"], "uk": ["ukrainien"], "fa": ["farsi", "persan"], "ar": ["arabe"],
             "bg": ["bulgare"], "bn": ["bengali"], "da": ["danois"], "mk": ["macédonien"]}


QUOTED = re.compile(r'[“"«][^“”"«»]{3,}[”"»]')
TAG = re.compile(r"\[([a-z]{2})\]")                           # language notes of Global Voices, such as [es]


def quotes_dropped(rows):
    """Sentences with a complete quotation in the source, and no quotation mark at all in the text."""
    base = [r for r in rows if QUOTED.search(r["en"])]
    return {"sentences": len(base)} | {s: sum(not re.search(r"[“”\"«»„]|''", r[s]) for r in base) for s in ("fr", *MODELS)}


def language_tags(rows):
    """What happens to [es] and the like. A tag written in words, such as [en espagnol], counts as kept."""
    base = [r for r in rows if TAG.search(r["en"])]
    out = {"sentences": len(base)}
    for s in ("fr", *MODELS):
        kinds = Counter()
        for r in base:
            wanted = set(TAG.findall(r["en"]))
            words = " ".join(re.findall(r"\[([^\]]{2,40})\]", r[s])).lower()
            missing = [c for c in wanted if not re.search(rf"\b{c}\b", words.replace("en ", "") if c == "en" else words)
                       and not any(n in words for n in LANGUAGES.get(c, ()))]
            # [en] in the output is a code; "en russe" is the French word "en" (in)
            other = set(TAG.findall(r[s])) - wanted
            kinds["kept" if not missing else "another_language" if other else "gone"] += 1
        out[s] = {k: kinds[k] for k in ("kept", "another_language", "gone")}
    return out


def lost_signs(rows):
    """Full count of the @, # and Latin letters that the second model cannot write. Made after a review, because the check
    "characters_dropped" misses some. A text loses a character if it has fewer of them than the source."""
    def lost(source, text):
        return any(text.count(c) < n for c, n in Counter(c for c in source if c in UNWRITABLE).items())

    base = [r for r in rows if set(r["en"]) & set(UNWRITABLE)]
    missed = [r for r in base if not dropped_characters(special(r["en"]), r["second"])]
    count = lambda group: {s: sum(lost(r["en"], r[s]) for r in group) for s in ("fr", *MODELS)}
    return {"all_sentences": len(rows), "source_has_one": len(base), "lost": count(base),
            "missed_by_the_check": {"sentences": len(missed), "ids": [r["id"] for r in missed], "lost": count(missed)}}


def broken_starts(rows):
    """Outputs that start with a small letter although the source starts with an ordinary capital letter."""
    return {s: [{"id": r["id"], "starts": r[s][:40]} for r in rows if re.match(r"[A-Z]", r["en"]) and r[s][:1].islower()]
            for s in ("fr", *MODELS)}


def one_change_at_a_time(rows):
    """BLEU when only one part of the typography is made the same on both sides."""
    steps = {"nothing": lambda t: t, "only apostrophes": lambda t: re.sub("[’‘]", "'", t),
             "only double quotes": lambda t: re.sub(r"« ?| ?»|[“”„]", '"', t), "everything": same_typography}
    out = {}
    for name, clean in steps.items():
        refs = [[clean(r["fr"]) for r in rows]]
        bleu = {m: BLEU().corpus_score([clean(r[m]) for r in rows], refs).score for m in MODELS}      # BLEU only, so it is fast
        out[name] = {m: round(v, 2) for m, v in bleu.items()} | {"second_minus_main": round(bleu["second"] - bleu["main"], 2)}
    return out


def opus_gap(rows, cfg):
    """Score on the sentences found in OPUS minus the score on the others. The two groups are drawn separately."""
    groups = [[r for r in rows if r["in_opus"]], [r for r in rows if not r["in_opus"]]]
    out, boots = {"sentences": [len(g) for g in groups]}, {}
    for m in MODELS:
        s = [Scorer([same_typography(r[m]) for r in g], [same_typography(r["fr"]) for r in g]) for g in groups]
        b = [x.samples(draws(len(g), 500, cfg["seed"] + k)) for k, (x, g) in enumerate(zip(s, groups))]
        score = [x.score() for x in s]
        boots[m] = {k: b[0][k] - b[1][k] for k in ("bleu", "chrf")}
        out[m] = {k: {"gap": round(score[0][k] - score[1][k], 2), "interval": [round(x, 2) for x in interval(boots[m][k])]}
                  for k in ("bleu", "chrf")}
    out["second_minus_main"] = {k: {"gap": round(out["second"][k]["gap"] - out["main"][k]["gap"], 2),
                                    "interval": [round(x, 2) for x in interval(boots["second"][k] - boots["main"][k])]}
                                for k in ("bleu", "chrf")}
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
           "one_change_at_a_time": one_change_at_a_time(rows), "opus_gap": opus_gap(rows, cfg),
           "broken_starts": broken_starts(rows), "lost_signs": lost_signs(rows),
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
