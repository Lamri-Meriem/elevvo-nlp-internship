"""The single final run on the test set.

    python -m src.final rehearse   # 40 validation records, to find bugs early
    python -m src.final test       # once only, after the final choices are committed
"""
import subprocess
import sys
import time

from src.baselines import MODELS
from src.charts import results as saved_results
from src.data import ROOT, load_config
from src.evaluation import (headline, load_scores, load_split, report, save_results,
                            save_scores, score_rows, show)

# Fixed before the test run (docs/decisions.md, decision 14)
PAIRS = [("tfidf_classifier", "nli_question_answer"), ("tfidf_classifier", "not_copied_rule"),
         ("tfidf_classifier", "tfidf_answer_only"), ("nli_question_answer", "length_only"),
         ("nli_sentences", "nli_question_answer")]
PAIR_VIEWS = ["full", "similar_length", "similar_length_no_stop", "equal_copying"]
RESULT_FILE = ROOT / "reports" / "results" / "test.json"


def check_ready():
    """Refuse to run twice, or with choices that are not committed."""
    if RESULT_FILE.exists():
        raise SystemExit("The test set was already used. It is used once only.")
    changed = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.strip()
    if changed:
        raise SystemExit(f"Commit the final choices first:\n{changed}")


def saved_nli(rows, split, name):
    """NLI scores left by an interrupted run, or None unless complete and in row order."""
    if not (ROOT / "data" / "scores" / split / f"{name}.parquet").exists():
        return None
    s = load_scores(split, name)
    complete = (s.record_id.equals(rows.record_id) and s.label.equals(rows.label)
                and s.answer.between(0, 1).all()
                and s.answer_no_stop[rows.similar_length].between(0, 1).all())
    return s if complete else None


def compare(rows, scores, thresholds):
    """Paired differences between models, first minus second."""
    from src.experiments import difference
    return {f"{a} minus {b}": {v: {k: difference(rows, scores[a], scores[b], v, k,
                                                 (thresholds[a]["rule"], thresholds[b]["rule"]))
                                   for k in ("precision", "recall", "auroc")} for v in PAIR_VIEWS}
            for a, b in PAIRS}


def main(mode):
    from src.experiments import sentence_by_sentence, whole_evidence
    from src.nli import Nli
    cfg = load_config()
    if mode == "test":
        check_ready()
        rows = load_split("test")
    else:
        rows = load_split("validation")
        ids = rows.record_id.drop_duplicates()
        short = rows.record_id[rows.similar_length].drop_duplicates()
        both = rows.record_id[rows.both_copied].drop_duplicates()
        rows = rows[rows.record_id.isin(set(ids[:25]) | set(short[:10]) | set(both[:5]))].reset_index(drop=True)
    # thresholds were chosen on validation and are only read here
    thresholds = {m: r["thresholds"] for m, r in saved_results("validation").items()}
    train, nli, asks = load_split("train"), Nli(), cfg["nli"]["with_question"]
    scorers = {name: (lambda m=make: score_rows(m().fit(train).score, rows))
               for name, make in MODELS.items()}
    scorers["nli_question_answer" if asks else "nli_answer"] = lambda: whole_evidence(nli, rows, asks)
    if "nli_sentences" in thresholds:
        scorers["nli_sentences"] = lambda: sentence_by_sentence(nli, rows, asks)

    results, saved = {}, {}
    for name, score in scorers.items():
        # docs/decisions.md, decision 16: only the slow NLI scores are reused
        scores = saved_nli(rows, mode, name) if mode == "test" and name.startswith("nli") else None
        if scores is not None:
            seconds = None  # the interrupted run did not save its runtime
            print(name, "reused", flush=True)
        else:
            start = time.time()
            scores = score()
            seconds = time.time() - start
            save_scores(scores, mode, name)
            print(name, f"{seconds:.0f}s", flush=True)
        saved[name] = scores
        results[name] = {**report(rows, scores, thresholds[name]), "seconds": seconds}
    show(results)
    pairs = lambda: compare(rows, saved, thresholds)
    if mode == "test":
        save_results(results, "test")
        save_results(pairs(), "test_comparisons")
        from src.tracking import log_run
        for name, r in results.items():
            log_run(f"{name}-test", {"model": name, "split": "test"}, headline(r), r["seconds"])
    else:
        print(pairs())


if __name__ == "__main__":
    if sys.argv[1:] not in (["rehearse"], ["test"]):
        raise SystemExit(__doc__)
    main(sys.argv[1])
