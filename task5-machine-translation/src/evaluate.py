"""Scores of both models. Runs once: it refuses if metrics.json already exists.

    python -m src.evaluate join       # Kaggle outputs -> translations.json, no score
    python -m src.evaluate            # translations.json -> metrics.json
"""
import sys
import time

import numpy as np

from src.data import CREDIT, RESULTS, ROOT, load_config, load_corpus, read_json, write_json
from src.metrics import Scorer, draws, interval, same_typography

WORK = ROOT / "kaggle_work"
MODELS = ("main", "second")


def alignment_cutoff(check, percentile):
    return round(float(np.percentile(check["labse_pilot_next_row"], percentile)), 4)


def join():
    """Put source, reference, outputs and alignment in one file. Every ID is checked."""
    if (RESULTS / "translations.json").exists():
        raise SystemExit("translations.json already exists. Nothing was changed.")
    cfg, corpus, ids = load_config(), load_corpus(), read_json(RESULTS / "sample_ids.json")
    check, out = read_json(WORK / "check" / "output.json"), read_json(WORK / "translate" / "output.json")
    assert check["evaluation_ids"] == out["evaluation_ids"] == ids["evaluation"] and check["pilot_ids"] == ids["pilot"]
    cutoff = alignment_cutoff(check, cfg["alignment"]["wrong_pair_percentile"])
    opus = {v: x for v, x in check["opus"].items() if "error" not in x}
    seen = {i for x in opus.values() for i in x["english_found_evaluation"]}
    write_json(RESULTS / "training_overlap.json", {
        "note": "Sentences also found in the OPUS copy of Global Voices (en-fr), after removing case, accents and punctuation. "
                "OPUS is the source of the training data of both models.",
        "rows_in_corpus": len(corpus), "rows_in_sample": len(ids["evaluation"]), "english_in_any_version_sample": len(seen),
        "pair_in_any_version_sample": len({i for x in opus.values() for i in x["pair_found_evaluation"]}),
        "versions": {v: {k: len(y) if isinstance(y, list) else y for k, y in x.items()} for v, x in opus.items()}})
    rows = [{"id": i, "en": corpus.en[i], "fr": corpus.fr[i], "main": m, "second": s, "alignment": a,
             "aligned": a > cutoff, "in_opus": i in seen, "similarity_main": sm, "similarity_second": ss}
            for i, m, s, a, sm, ss in zip(ids["evaluation"], out["main"], out["second"], check["labse_evaluation"],
                                          out["labse_main"], out["labse_second"], strict=True)]
    assert all(r["main"].strip() and r["second"].strip() for r in rows)
    keys = ("gpu", "torch", "transformers", "seconds", "reached_max_length", "unknown_tokens_in_source")
    write_json(RESULTS / "translations.json", {
        "credit": CREDIT + " 'fr' is the human translation, 'main' and 'second' are machine translations of 'en'.",
        "models": cfg["models"], "decoding": cfg["decoding"], "alignment_cutoff": cutoff,
        "run": {k: out.get(k, check.get(k)) for k in keys}, "rows": rows})
    print("cutoff", cutoff, "badly aligned", sum(not r["aligned"] for r in rows))


def parts(scorer):
    """What BLEU and chrF are made of."""
    b = scorer.metrics["bleu"]._compute_score_from_stats(scorer.stats["bleu"].sum(axis=0).tolist())
    c = scorer.stats["chrf"].sum(axis=0).reshape(-1, 3)          # output, reference, matches for each n-gram size
    return {"ngram_precision": [round(p, 2) for p in b.precisions], "brevity_penalty": round(b.bp, 4),
            "length_ratio": round(b.ratio, 4), "chrf_precision": round(float((c[:, 2] / c[:, 0]).mean() * 100), 2),
            "chrf_recall": round(float((c[:, 2] / c[:, 1]).mean() * 100), 2)}


def view(rows, cfg, clean=lambda t: t):
    refs = [clean(r["fr"]) for r in rows]
    wrong = refs[1:] + refs[:1]
    systems = {"main": [clean(r["main"]) for r in rows], "second": [clean(r["second"]) for r in rows],
               "copy_source": [clean(r["en"]) for r in rows], "wrong_reference": wrong}
    picks = draws(len(rows), cfg["evaluation"]["bootstrap_samples"], cfg["seed"])
    result, boots = {"sentences": len(rows)}, {}
    for name, texts in systems.items():
        s = Scorer(texts, refs)
        boots[name] = s.samples(picks)
        result[name] = {k: {"score": round(v, 2), "interval": [round(x, 2) for x in interval(boots[name][k])]}
                        for k, v in s.score().items()} | {"parts": parts(s)}
        result["signatures"] = s.signatures
    result["second_minus_main"] = {
        k: {"score": round(result["second"][k]["score"] - result["main"][k]["score"], 2),
            "interval": [round(x, 2) for x in interval(boots["second"][k] - boots["main"][k])]} for k in ("bleu", "chrf")}
    return result


def main():
    if (RESULTS / "metrics.json").exists():
        raise SystemExit("metrics.json already exists: the evaluation was already run. Nothing was changed.")
    start, cfg, data = time.time(), load_config(), read_json(RESULTS / "translations.json")
    every = data["rows"]
    rows = [r for r in every if r["aligned"]]
    words = np.array([len(r["en"].split()) for r in rows])
    low, high = (int(x) for x in np.percentile(words, [100 / 3, 200 / 3]))
    views = {"aligned": view(rows, cfg), "all_pairs": view(every, cfg), "same_typography": view(rows, cfg, same_typography)}
    in_opus = np.array([r["in_opus"] for r in rows])
    for name, keep in (("English sentence in OPUS", in_opus), ("English sentence not in OPUS", ~in_opus)):
        views[f"opus: {name}"] = view([r for r, k in zip(rows, keep) if k], cfg, same_typography)
    for name, keep in ((f"up to {low} words", words <= low), (f"{low + 1} to {high} words", (words > low) & (words <= high)),
                       (f"more than {high} words", words > high)):
        views[f"length: {name}"] = view([r for r, k in zip(rows, keep) if k], cfg)
    exact = {m: {"all": sum(same_typography(r[m]) == same_typography(r["fr"]) for r in rows),
                 "15_words_or_more": sum(same_typography(r[m]) == same_typography(r["fr"]) for r, w in zip(rows, words) if w >= 15)}
             for m in MODELS}
    write_json(RESULTS / "metrics.json", {
        "main_view": "aligned", "views": views, "same_as_reference": exact,
        "sentences_with_15_words_or_more": int((words >= 15).sum()),
        "identical_outputs": sum(r["main"] == r["second"] for r in rows), "seconds": round(time.time() - start, 1)})
    from src.tracking import log_run
    for m in MODELS:
        log_run(m, {"model": data["models"][m]["name"], **data["decoding"]},
                {k: views["aligned"][m][k]["score"] for k in ("bleu", "chrf")}, data["run"]["seconds"][m])
    for name, v in views.items():
        print(name, v["sentences"], {m: (v[m]["bleu"]["score"], v[m]["chrf"]["score"]) for m in MODELS}, v["second_minus_main"])


if __name__ == "__main__":
    join() if sys.argv[1:] == ["join"] else main()
