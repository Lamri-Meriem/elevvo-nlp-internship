"""Error analysis on validation:  python -m src.errors"""
import numpy as np
import pandas as pd

from src.charts import results as saved_results
from src.data import ROOT, word_count
from src.evaluation import load_scores, load_split, save_results

ANSWER_BINS = [0, 1, 2, 3, 5, 10, 1000]
ANSWER_NAMES = ["1", "2", "3", "4-5", "6-10", "11+"]
EVIDENCE_NAMES = ["shortest quarter", "second quarter", "third quarter", "longest quarter"]


def wilson(errors, n):
    """95% interval for a share, which also works near 0% and 100%."""
    z, p = 1.96, errors / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def flagged_rows(model):
    rows = load_split("validation")
    threshold = saved_results("validation")[model]["thresholds"]["rule"]
    rows["score"] = load_scores("validation", model).answer
    rows["error"] = (rows.score >= threshold) != (rows.label == 1)
    rows["answer_words"] = pd.cut(word_count(rows.answer), ANSWER_BINS, labels=ANSWER_NAMES)
    words = word_count(rows.evidence)
    cuts = word_count(load_split("train").evidence).quantile([0.25, 0.5, 0.75])
    rows["evidence_words"] = pd.cut(words, [0, *cuts, 10**6], labels=EVIDENCE_NAMES)
    return rows, [float(c) for c in cuts]


def by_length(rows, column):
    """False alarms on right answers and misses on hallucinated ones, per bin."""
    table = {}
    for name, part in rows.groupby(column, observed=True):
        table[name] = {}
        for label, kind in ((0, "false_alarms"), (1, "misses")):
            e = part.error[part.label == label]
            if len(e):
                table[name][kind] = {"n": len(e), "errors": int(e.sum()),
                                     "rate": float(e.mean()), "ci": wilson(e.sum(), len(e))}
    return table


def judging_sample(rows, size=30, seed=42):
    """Hallucinated answers that NLI finds supported, for the user to judge."""
    supported = load_scores("validation", "nli_question_answer").answer_entailment >= 0.9
    pool = rows[(rows.label == 1) & supported]
    lines = ["# Are these labels right? Sample for the user to judge", "",
             "**Status: not yet reviewed by a human.**", "",
             f"{len(pool)} of the {int((rows.label == 1).sum()):,} hallucinated validation answers are "
             "rated as supported by NLI, with a probability of at least 0.9. These are "
             f"{size} of them, picked at random (seed {seed}).", "",
             "They were picked because NLI and the label disagree. So this sample cannot tell",
             "how many labels are wrong in the whole dataset.", "",
             "For each one, write a verdict: **model wrong** (the answer really conflicts with",
             "or goes beyond the evidence), **label debatable** (the evidence supports the",
             "answer), or **unclear**.", ""]
    for i, r in enumerate(pool.sample(size, random_state=seed).itertuples(), 1):
        right = rows.answer[(rows.record_id == r.record_id) & (rows.label == 0)].iloc[0]
        lines += [f"## {i}. Record {r.record_id}", f"- **Evidence:** {r.evidence.strip()}",
                  f"- **Question:** {r.question.strip()}", f"- **Right answer:** {right}",
                  f"- **Answer labelled hallucinated:** {r.answer}",
                  "- **Your verdict:** not yet reviewed by a human", ""]
    (ROOT / "docs" / "labels-to-judge.md").write_text("\n".join(lines), encoding="utf-8")
    return {"pool": len(pool), "sample": size}


def main():
    out = {}
    for model in ("tfidf_classifier", "not_copied_rule", "nli_question_answer"):
        rows, cuts = flagged_rows(model)
        out[model] = {"by_answer_words": by_length(rows, "answer_words"),
                      "by_evidence_words": by_length(rows, "evidence_words")}
        for view, table in out[model].items():
            print(f"\n{model} {view}")
            for name, kinds in table.items():
                print(f"  {name:17}", {k: f"{v['errors']}/{v['n']} = {v['rate']:.1%} [{v['ci'][0]:.0%}, {v['ci'][1]:.0%}]"
                                       for k, v in kinds.items()})
    out["evidence_word_cuts"] = cuts
    out["judging_sample"] = judging_sample(load_split("validation"))
    print(out["judging_sample"], cuts)
    save_results(out, "errors")


if __name__ == "__main__":
    main()
