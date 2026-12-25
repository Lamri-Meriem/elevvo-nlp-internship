"""Scores and automatic checks. The two real evaluations run once: they refuse if their result is already saved.

    python -m src.evaluate pilot           # validation articles, to try the code; nothing is saved in reports/
    python -m src.evaluate news            # the test sample      -> metrics.json, per_article.json, checks.json
    python -m src.evaluate billsum-mini    # to try the code
    python -m src.evaluate billsum         # bonus 2              -> billsum.json, billsum_per_bill.json

They read the outputs of the Kaggle notebooks in kaggle_work/, which hold full texts and stay on this computer.
"""
import gzip
import json
import sys
import time

import numpy as np

from src.checks import CHECKS, check, copying
from src.data import RESULTS, ROOT, file_hash, load_config, read_json, write_json
from src.extractive import lead, oracle, random_pick, textrank, textrank_scores
from src.rouge import NAMES, SETTINGS, Rouge, draws, interval, mean_and_interval, one_per_line, table, wilson
from src.text import sentences, words

WORK = ROOT / "kaggle_work"


def read_texts(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def refuse_if_saved(name):
    if (RESULTS / name).exists():
        raise SystemExit(f"{name} already exists: this evaluation was already run. Nothing was changed.")


def pick(sents, positions):
    return "\n".join(sents[i] for i in positions)


def compact(path, value):
    """One line per system, so that the file stays small and readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False, separators=(',', ':'))}" for k, v in value.items())
    path.write_text("{\n" + body + "\n}\n", encoding="utf-8")


def summary_lengths(texts):
    n = np.array([len(words(t)) for t in texts])
    return {"mean_words": round(float(n.mean()), 1), "median_words": int(np.median(n)),
            "mean_sentences": round(float(np.mean([one_per_line(t).count("\n") + 1 for t in texts])), 2)}


def view(f1, rows, cfg, baseline="lead3"):
    """All systems on the same articles and the same resamples, and each one minus the baseline."""
    rows = np.asarray(rows)
    picks = draws(len(rows), cfg["evaluation"]["bootstrap_samples"], cfg["seed"])
    return {"texts": len(rows), "scores": {s: table(v[rows], picks) for s, v in f1.items()},
            f"minus_{baseline}": {s: table(v[rows] - f1[baseline][rows], picks) for s, v in f1.items() if s != baseline}}


def gap(a, b, cfg):
    """Mean of group a minus mean of group b, two different groups of articles."""
    n, seed = cfg["evaluation"]["bootstrap_samples"], cfg["seed"]
    out = {}
    for i, name in enumerate(NAMES):
        x, y = 100 * a[:, i], 100 * b[:, i]
        boot = x[draws(len(x), n, seed)].mean(1) - y[draws(len(y), n, seed + 1)].mean(1)
        out[name] = {"score": round(float(x.mean() - y.mean()), 2), "interval": interval(boot)}
    return out


def unseen_part(rows, out, oracles):
    """For the articles that do not fit: is the content of the human summary in the part that the model never saw?"""
    long, beyond, only_unseen, known = out["truncated_positions"], 0, 0, 0
    tokens_lost = []
    for i in long:
        article, seen = rows[i]["article"], out["seen_characters"][i]
        sents, positions, at = sentences(article), [], 0
        for s in sents:
            at = article.find(s[:30], at)
            positions.append(at)
            at += 1
        beyond += any(positions[k] >= seen for k in oracles[i])
        reference, first, second = set(words(rows[i]["reference"])), set(words(article[:seen])), set(words(article[seen:]))
        known += len(reference & (first | second))
        only_unseen += len(reference & (second - first))
        tokens_lost.append(1 - 1024 / out["tokens"][i])
    return {"articles": len(long), "mean_share_of_tokens_lost": round(float(np.mean(tokens_lost)), 3),
            "oracle_needs_the_unseen_part": beyond, "reference_words_found_in_the_article": known,
            "reference_words_found_only_in_the_unseen_part": only_unseen}


def rates(texts, sources):
    """How many summaries have at least one flag of each check. The same definition for every system."""
    found = [check(t, a) for t, a in zip(texts, sources)]
    n = len(texts)
    result = {k: {"summaries": (c := sum(k in f for f in found)), "rate": round(c / n, 4), "interval": wilson(c, n)} for k in CHECKS}
    c = sum(any(k != "notice" for k in f) for f in found)
    result["any_number_or_name"] = {"summaries": c, "rate": round(c / n, 4), "interval": wilson(c, n)}
    return result, found


def copied(texts, sources):
    c = [copying(t, a) for t, a in zip(texts, sources)]
    total = {k: sum(x[k] for x in c) for k in c[0]}
    return {"copied_sentences": round(total["copied_sentences"] / total["sentences"], 4),
            "copied_words": round(total["copied_words"] / total["words"], 4),
            "novel_2grams": round(total["novel_2grams"] / total["pairs"], 4),
            "median_longest_copy": int(np.median([x["longest_copy"] for x in c])),
            "summaries_fully_copied": sum(x["copied_sentences"] == x["sentences"] for x in c)}


def supported(out, cfg):
    """MiniCheck: sentences, and summaries with at least one sentence, below the threshold."""
    t, result = cfg["fact_check"]["threshold"], {}
    for name, rows in out["support"].items():
        every = [p for r in rows for p in r]
        low = sum(p < t for p in every)
        some = sum(any(p < t for p in r) for r in rows)
        result[name] = {"sentences": len(every), "not_supported": low, "rate": round(low / len(every), 4), "interval": wilson(low, len(every)),
                        "summaries_with_one": some, "summaries_rate": round(some / len(rows), 4)}
    return result


def news(job, folder):
    cfg, start = load_config(), time.time()
    source = WORK / job / "output.json"
    out, rows = read_json(source), read_texts(WORK / "data" / ("news_sample.json.gz" if job == "test" else "news_pilot.json.gz"))
    assert [r["id"] for r in rows] == out["ids"]
    articles, references = [r["article"] for r in rows], [r["reference"] for r in rows]
    split = [sentences(a) for a in articles]
    e = cfg["extractive"]
    oracles = [oracle(s, r, e["sentences"]) for s, r in zip(split, references)]
    systems = {
        "bart": out["main"], "lead3": [pick(s, lead(s, e["sentences"])) for s in split],
        "textrank": [pick(s, textrank(s, e["sentences"], e["damping"])) for s in split],
        "random3": [pick(s, random_pick(s, r["id"], cfg["seed"], e["sentences"])) for s, r in zip(split, rows)],
        "oracle": [pick(s, o) for s, o in zip(split, oracles)], "wrong_reference": references[1:] + references[:1]}
    rouge = Rouge()
    scored = {s: rouge.score(t, references) for s, t in systems.items()}
    f1 = {s: v["f1"] for s, v in scored.items()}
    long = np.array(out["truncated_positions"], dtype=int)
    fits = np.setdiff1d(np.arange(len(rows)), long)
    data = read_json(RESULTS / "data.json")["news"] if job == "test" else None
    near = set(data["test_and_train"]["near_duplicate_ids_sample"]) if data else set()
    apart = [i for i, r in enumerate(rows) if r["id"] not in near]
    noisy = [i for i, r in enumerate(references) if "READ" in r or "CLICK HERE" in r.upper()]
    views = {"all": view(f1, range(len(rows)), cfg), "article fits": view(f1, fits, cfg), "article truncated": view(f1, long, cfg)}
    if near:
        views["without near-duplicates of training articles"] = view(f1, apart, cfg)
    runs = {"bart": f1["bart"][long]}
    for name in [f"first_{n}" for n in cfg["truncation"]["shorter_inputs"]] + ["whole_article"]:
        runs[name] = rouge.score(out[name], [references[i] for i in long])["f1"]
    tokens = np.array(out["tokens"])
    limit = cfg["model"]["max_input_tokens"]
    below, above = np.flatnonzero((tokens > limit - 200) & (tokens <= limit)), np.flatnonzero((tokens > limit) & (tokens <= limit + 200))
    advantage = f1["bart"] - f1["lead3"]
    truncation = {
        "articles": len(rows), "truncated": len(long), "share": round(len(long) / len(rows), 4), "interval": wilson(len(long), len(rows)),
        "same_articles_other_inputs": view(runs, range(len(long)), cfg, "bart"),
        "just_above_minus_just_below_the_limit": {"tokens": 200, "above": len(above), "below": len(below), "bart": gap(f1["bart"][above], f1["bart"][below], cfg),
                                                  "lead3": gap(f1["lead3"][above], f1["lead3"][below], cfg)},
        "truncated_minus_fits": {"bart": gap(f1["bart"][long], f1["bart"][fits], cfg), "lead3": gap(f1["lead3"][long], f1["lead3"][fits], cfg),
                                 "bart_minus_lead3": gap(advantage[long], advantage[fits], cfg)},
        "unseen_part": unseen_part(rows, out, oracles)}
    checks, flags = {}, {}
    for s in ("bart", "reference", "lead3"):
        checks[s], flags[s] = rates(references if s == "reference" else systems[s], articles)
    result = {
        "main_metric": cfg["evaluation"]["main_metric"], "settings": SETTINGS, "outputs_sha256": file_hash(source),
        "run": {k: out[k] for k in ("gpu", "torch", "transformers", "runs")}, "views": views, "truncation": truncation,
        "precision_and_recall": {s: {k: {n: round(100 * float(v[k][:, i].mean()), 2) for i, n in enumerate(NAMES)} for k in ("precision", "recall")}
                                 for s, v in scored.items()},
        "lengths": {s: summary_lengths(t) for s, t in {**systems, "reference": references}.items()},
        "references_with_READ_or_CLICK_HERE": len(noisy),
        "bart_beats_lead3_on_rouge2": int((advantage[:, 1] > 0).sum()), "lead3_beats_bart_on_rouge2": int((advantage[:, 1] < 0).sum())}
    write_json(folder / "metrics.json", result)
    write_json(folder / "checks.json", {
        "note": "Automatic checks against the full cleaned article. The definitions are in src/checks.py. A flag is not always an error.",
        "summaries": len(rows), "flags": checks, "copying": {"bart": copied(out["main"], articles), "reference": copied(references, articles)},
        "minicheck": supported(out, cfg),
        "flagged_ids": {s: {k: [rows[i]["id"] for i, f in enumerate(flags[s]) if k in f] for k in CHECKS} for s in ("bart", "reference")}})
    as_list = lambda a: [[round(100 * float(x), 1) for x in r] for r in a]
    compact(folder / "per_article.json", {
        "note": "F1 x 100 of each article, in the order of ids: [ROUGE-1, ROUGE-2, ROUGE-Lsum]. No text is published.",
        "ids": [r["id"] for r in rows], "tokens": [int(t) for t in tokens], **{s: as_list(v) for s, v in f1.items()},
        "truncated_ids": [rows[i]["id"] for i in long], **{f"truncated_{k}": as_list(v) for k, v in runs.items() if k != "bart"}})
    print(json.dumps({"views": {v: {s: [m[n]["score"] for n in NAMES] for s, m in x["scores"].items()} for v, x in views.items()},
                      "truncation": truncation, "lengths": result["lengths"], "flags": checks, "minicheck": supported(out, cfg)}, indent=1))
    print("seconds", round(time.time() - start, 1))
    return result


def budget(sents, order, limit):
    """Sentences in the given order, while the total stays under `limit` words. At least one. Printed in the order of the text."""
    keep, used = [], 0
    for i in order:
        n = len(words(sents[i]))
        if keep and used + n > limit:
            break
        keep.append(int(i))
        used += n
    return sorted(keep)


def billsum(job, folder):
    cfg = load_config()
    b, source = cfg["billsum"], WORK / job / "output.json"
    out = read_json(source)
    if job == "finetune":
        rows = read_texts(WORK / "data" / "billsum_sample.json.gz")
    else:
        rows = read_texts(WORK / "data" / "billsum_mini.json.gz")
    assert [r["row"] for r in rows] == out["test_rows"]
    texts, references = [r["text"] for r in rows], [r["reference"] for r in rows]
    split = [sentences(t) for t in texts]
    size = round(read_json(RESULTS / "data.json")["billsum"]["summary_words"]["mean"])
    systems = {
        "after": out["after"], "before": out["before"], "before_long": out["before_long"],
        "lead3": [pick(s, lead(s)) for s in split], "lead_same_length": [pick(s, budget(s, range(len(s)), size)) for s in split],
        "textrank_same_length": [pick(s, budget(s, np.argsort(-textrank_scores(s, cfg["extractive"]["damping"]), kind="stable"), size))
                                 for s in split],
        "wrong_reference": references[1:] + references[:1]}
    rouge = Rouge()
    lines = ["\n".join(sentences(r)) for r in references]
    f1 = {s: rouge.score(t, lines)["f1"] for s, t in systems.items()}
    checks = {s: rates(t, texts)[0] for s, t in {**{k: out[k] for k in ("after", "before", "before_long")}, "reference": references}.items()}
    long = [i for i, r in enumerate(rows) if r["tokens"] > b["max_input_tokens"]]
    fits = [i for i in range(len(rows)) if i not in set(long)]
    views = {"all": view(f1, range(len(rows)), cfg, "before")}
    if long and fits:
        views |= {"bill truncated": view(f1, long, cfg, "before"), "bill fits": view(f1, fits, cfg, "before")}
    result = {
        "settings": SETTINGS | {"rougeLsum": "one sentence per line, NLTK Punkt, for the summaries and the references"},
        "outputs_sha256": file_hash(source), "word_budget_of_the_same_length_baselines": size,
        "run": {k: out[k] for k in ("gpu", "torch", "transformers", "parameters", "training_bills", "runs", "training", "validation_loss", "training_loss")},
        "views": views, "lengths": {s: summary_lengths(t) for s, t in {**systems, "reference": references}.items()},
        "flags": checks, "copying": {s: copied(t, texts) for s, t in {"after": out["after"], "before": out["before"], "reference": references}.items()}}
    write_json(folder / "billsum.json", result)
    compact(folder / "billsum_per_bill.json", {
        "note": "F1 x 100 of each bill, in the order of rows: [ROUGE-1, ROUGE-2, ROUGE-Lsum].", "rows": out["test_rows"],
        "tokens": [r["tokens"] for r in rows], **{s: [[round(100 * float(x), 1) for x in r] for r in v] for s, v in f1.items()}})
    print(json.dumps({"scores": {v: {s: [m[n]["score"] for n in NAMES] for s, m in x["scores"].items()} for v, x in views.items()},
                      "lengths": result["lengths"], "flags": checks, "copying": result["copying"], "loss": out["validation_loss"]}, indent=1))


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "news":
        refuse_if_saved("metrics.json")
        news("test", RESULTS)
    elif task == "pilot":
        news("pilot", WORK / "pilot" / "results")
    elif task == "billsum":
        refuse_if_saved("billsum.json")
        billsum("finetune", RESULTS)
    elif task == "billsum-mini":
        billsum("finetune-mini", WORK / "finetune-mini" / "results")
    else:
        raise SystemExit(__doc__)
