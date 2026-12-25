"""NLI experiments on validation:  python -m src.experiments inputs|wrong|wrong-summary|sample|sentences"""
import sys
import time

import numpy as np
import pandas as pd

from src.data import load_config
from src.evaluation import (headline, load_scores, load_split, pick_thresholds, report,
                            save_results, save_scores, show, view)
from src.metrics import bootstrap, choose_threshold, evaluate, interval
from src.nli import Nli, hypotheses
from src.sentences import split_sentences


def versions(rows):
    """Answer versions with the rows that need them. The version without the final
    full stop is only reported on similar-length records."""
    return ("answer", np.ones(len(rows), bool)), ("answer_no_stop", rows.similar_length.to_numpy())


def whole_evidence(nli, rows, with_question, evidence=None):
    """Score both answer versions against the whole evidence, keeping all outputs."""
    evidence = rows.evidence if evidence is None else evidence
    out = rows[["record_id", "label"]].copy()
    for column, used in versions(rows):
        probs = nli.predict(evidence[used], hypotheses(rows[used], column, with_question))
        out.loc[used, column] = 1 - probs["entailment"]
        for name, values in probs.items():
            out.loc[used, f"{column}_{name}"] = values
    return out


def sentence_by_sentence(nli, rows, with_question):
    """Score = 1 - the best entailment over the evidence sentences."""
    out = rows[["record_id", "label"]].copy()
    for column, used in versions(rows):
        sentences = rows.evidence[used].map(split_sentences)
        owner = np.repeat(np.arange(len(sentences)), sentences.map(len))
        premises = [s for group in sentences for s in group]
        texts = hypotheses(rows[used], column, with_question)
        entail = nli.predict(premises, [texts[i] for i in owner])["entailment"]
        out.loc[used, column] = 1 - pd.Series(entail).groupby(owner).max().to_numpy()
    return out


def difference(rows, first, second, view_name, metric="auroc", thresholds=(0.5, 0.5)):
    """First minus second on one view, with a 95% interval from shared resamples.
    AUROC does not use the thresholds; the other metrics do."""
    cfg, values = load_config(), []
    points = []
    for scores, threshold in zip((first, second), thresholds):
        labels, s, groups = view(rows, scores, view_name)
        points.append(evaluate(labels, s, threshold)[metric])
        values.append(bootstrap(labels, s, threshold, groups, cfg["evaluation"]["bootstrap_samples"],
                                cfg["seed"])[metric])
    return {"difference": points[0] - points[1], "ci": interval(values[0] - values[1])}


def finish(name, rows, scores, seconds, config):
    from src.tracking import log_run
    save_scores(scores, "validation", name)
    result = {**report(rows, scores, pick_thresholds(rows, scores)), "seconds": seconds}
    log_run(f"{name}-validation", {"model": name, "split": "validation", **config},
            headline(result), seconds)
    if "sample" not in config or not config["sample"]:  # only full validation runs belong there
        save_results({name: result}, "validation")
    show({name: result})
    return result


def run_inputs():
    rows, nli, cfg = load_split("validation"), Nli(), load_config()["nli"]
    scores = {}
    for name, with_question in (("nli_answer", False), ("nli_question_answer", True)):
        start = time.time()
        scores[name] = whole_evidence(nli, rows, with_question)
        finish(name, rows, scores[name], time.time() - start, {**cfg, "with_question": with_question})
    diffs = {v: difference(rows, scores["nli_question_answer"], scores["nli_answer"], v)
             for v in ("full", "similar_length_no_stop")}
    print("question+answer minus answer, AUROC:", diffs)
    save_results({"question_minus_answer_auroc": diffs}, "experiments")


def wrong_evidence(rows, seed):
    """Give every record the evidence of a record from another evidence group."""
    records = rows.drop_duplicates("record_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    donor = rng.permutation(len(records))
    groups = records.group_id.to_numpy()
    while (clash := np.flatnonzero(groups == groups[donor])).size:
        for i in clash:
            j = rng.integers(len(records))
            donor[i], donor[j] = donor[j], donor[i]
    swapped = dict(zip(records.record_id, records.evidence.to_numpy()[donor]))
    return rows.record_id.map(swapped)


def top_output(scores):
    """Share of answers for which each NLI output is the largest."""
    top = scores[[f"answer_{n}" for n in ("entailment", "neutral", "contradiction")]].idxmax(axis=1)
    return top.str.replace("answer_", "").value_counts(normalize=True).to_dict()


def wrong_summary(rows, base, wrong, threshold, seed):
    """Compare real and wrong evidence, separately for right and hallucinated answers."""
    result = {"threshold": threshold}
    for label, name in ((0, "right"), (1, "hallucinated")):
        m = (rows.label == label).to_numpy()
        change = (wrong.answer - base.answer)[m].to_numpy()
        draws = np.random.default_rng(seed).integers(0, len(change), (1000, len(change)))
        result[name] = {
            "mean_score_real": base.answer[m].mean(), "mean_score_wrong": wrong.answer[m].mean(),
            "mean_change": change.mean(), "mean_change_ci": interval(change[draws].mean(axis=1)),
            "share_changed_over_0.1": (abs(change) > 0.1).mean(),
            "top_output_real": top_output(base[m]), "top_output_wrong": top_output(wrong[m]),
            "flagged_real": (base.answer[m] >= threshold).mean(),
            "flagged_wrong": (wrong.answer[m] >= threshold).mean()}
    result["auroc_real"] = evaluate(rows.label, base.answer, 0.5)["auroc"]
    result["auroc_wrong"] = evaluate(rows.label, wrong.answer, 0.5)["auroc"]
    return result


def run_wrong(with_question, score=True):
    """With score=False, only the summary is rebuilt from the saved scores."""
    rows, cfg = load_split("validation"), load_config()
    base = load_scores("validation", "nli_question_answer" if with_question else "nli_answer")
    if score:
        from src.tracking import log_run
        start = time.time()
        wrong = whole_evidence(Nli(), rows, with_question, wrong_evidence(rows, cfg["seed"]))
        seconds = time.time() - start
        save_scores(wrong, "validation", "nli_wrong_evidence")
        log_run("nli_wrong_evidence-validation", {**cfg["nli"], "with_question": with_question},
                {"mean_score": float(wrong.answer.mean())}, seconds)
    wrong = load_scores("validation", "nli_wrong_evidence")
    result = wrong_summary(rows, base, wrong, pick_thresholds(rows, base)["rule"], cfg["seed"])
    save_results({"wrong_evidence": result}, "experiments")
    for k, v in result.items():
        print(k, v)


def run_sentences(with_question, sample):
    rows, nli, cfg = load_split("validation"), Nli(), load_config()
    base = load_scores("validation", "nli_question_answer" if with_question else "nli_answer")
    if sample:
        ids = rows.record_id.drop_duplicates().sample(sample, random_state=cfg["seed"])
        keep = rows.record_id.isin(ids)
        rows, base = rows[keep].reset_index(drop=True), base[keep].reset_index(drop=True)
    start = time.time()
    scores = sentence_by_sentence(nli, rows, with_question)
    seconds = time.time() - start
    settings = {**cfg["nli"], "with_question": with_question, "sentences": True}
    name = f"nli_sentences_sample{sample}" if sample else "nli_sentences"
    finish(name, rows, scores, seconds, {**settings, "sample": sample})
    out = {"seconds": seconds, "records": rows.record_id.nunique(),
           "sentences_minus_whole_auroc": {v: difference(rows, scores, base, v)
                                           for v in ("full", "similar_length_no_stop")}}
    # false alarms on right answers when both versions catch the same share of hallucinations
    y = rows.label.to_numpy()
    out["false_alarm_rate_at_90_recall"] = {}
    for key, s in (("whole", base.answer.to_numpy()), ("sentences", scores.answer.to_numpy())):
        cut = np.sort(s[y == 1])[int(np.floor(0.1 * (y == 1).sum()))]
        out["false_alarm_rate_at_90_recall"][key] = float((s[y == 0] >= cut).mean())
    print(out)
    save_results({name: out}, "experiments")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "inputs":
        run_inputs()
    else:
        with_question = load_config()["nli"]["with_question"]
        {"wrong": lambda: run_wrong(with_question),
         "wrong-summary": lambda: run_wrong(with_question, score=False),
         "sample": lambda: run_sentences(with_question, 300),
         "sentences": lambda: run_sentences(with_question, 0)}[command]()
