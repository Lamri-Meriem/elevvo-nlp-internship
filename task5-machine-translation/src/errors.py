"""Count the error types that repeat, for both models and for the human reference.

    python -m src.errors glossary   # how often references outside the sample use the "usual" French terms
    python -m src.errors            # translations.json -> checks.json
"""
import re
import sys
from math import comb

import numpy as np

from src.checks import GLOSSARY, applies, check, plain, terms
from src.data import CREDIT, RESULTS, load_config, load_corpus, read_json, write_json
from src.metrics import wilson

SYSTEMS = ("main", "second", "fr")          # "fr" is the human reference, used as a control
EXAMPLES = 8


def sign_test(a, b):
    """Two-sided exact test: are a and b, the sentences flagged for only one model, like coin flips?"""
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def glossary():
    """Rows outside the sample only."""
    ids = read_json(RESULTS / "sample_ids.json")
    corpus = load_corpus().drop(index=ids["evaluation"] + ids["pilot"])
    out = {}
    for term, (en, fr) in GLOSSARY.items():
        rows = corpus[corpus.en.str.contains(re.sub(r"\((?!\?)", "(?:", en), case=False, regex=True)]
        good = sum(bool(re.search(fr, plain(t), re.I)) for t in rows.fr)
        out[term] = {"rows": len(rows), "usual_form_in_reference": round(good / max(1, len(rows)), 3)}
        print(term, out[term])
    write_json(RESULTS / "glossary.json", {"note": "Share of human translations, outside the sample, that use a usual form.",
                                          "terms": out})


def main():
    data, cfg = read_json(RESULTS / "translations.json"), load_config()
    rows = [r for r in data["rows"] if r["aligned"]]
    cutoff = data["alignment_cutoff"]
    can = [applies(r["en"], r["fr"]) | {"far_meaning": True} for r in rows]
    flags = {}
    for s in SYSTEMS:
        flags[s] = [check(r["en"], r[s], r["fr"]) for r in rows]
        for r, f in zip(rows, flags[s]):
            value = r["alignment"] if s == "fr" else r[f"similarity_{s}"]
            f["far_meaning"] = [value] if value <= cutoff else []
    rng, out = np.random.default_rng(cfg["seed"]), {}
    for kind in flags["main"][0]:
        base = [i for i, c in enumerate(can) if c.get(kind, True)]
        hit = {s: {i for i in base if flags[s][i][kind]} for s in SYSTEMS}
        entry = {"sentences_checked": len(base)}
        for s in SYSTEMS:
            entry[s] = {"flagged": len(hit[s]), "rate": round(len(hit[s]) / max(1, len(base)), 4), "interval": wilson(len(hit[s]), len(base))}
        only_main, only_second = hit["main"] - hit["second"], hit["second"] - hit["main"]
        entry["both_models"] = len(hit["main"] & hit["second"])
        entry["only_main"], entry["only_second"] = len(only_main), len(only_second)
        entry["p_value"] = round(sign_test(len(only_main), len(only_second)), 5)
        if kind == "unusual_term":
            entry["by_term"] = {t: {"in_source": sum(t in term_list for term_list in (terms(r["en"]) for r in rows)),
                                    **{s: sum(t in flags[s][i][kind] for i in base) for s in SYSTEMS}} for t in GLOSSARY}
        for s in ("main", "second"):
            pick = sorted(hit[s])
            pick = [pick[k] for k in sorted(rng.choice(len(pick), min(EXAMPLES, len(pick)), replace=False))] if pick else []
            entry[s]["examples"] = [{"id": rows[i]["id"], "found": flags[s][i][kind], "en": rows[i]["en"], "output": rows[i][s],
                                     "reference": rows[i]["fr"]} for i in pick]
        out[kind] = entry
        print(f"{kind:24}", len(base), {s: len(hit[s]) for s in SYSTEMS}, "only main/second", len(only_main), len(only_second), entry["p_value"])
    write_json(RESULTS / "checks.json", {"credit": CREDIT, "note": "Automatic flags: suspicions, not proven errors. 'fr' is the human reference.",
                                         "sentences": len(rows), "checks": out})


if __name__ == "__main__":
    glossary() if sys.argv[1:] == ["glossary"] else main()
