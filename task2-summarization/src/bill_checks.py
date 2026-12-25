"""Bonus 2, two checks made after the scores were seen.

    python -m src.bill_checks share    # on Kaggle, no GPU -> output.json
    python -m src.bill_checks save     # on this computer  -> reports/results/bill_checks.json

1. Could the fine-tuned model remember a summary? Bills that look like a test bill were removed from the training, but only by their TEXT. This compares the human SUMMARIES:
how much of a test summary (groups of 8 words) is in ONE summary used in training? Then the gain is given with and without
these bills. No score leaves this computer.

2. Numbers that are not in the bill: which ones are years, which ones only number the points of a list ("(7)"), and which
ones are something else. 20 flagged bills were read, see bill_flags_notes.txt.
"""
import re
import sys

import numpy as np

from src.data import RESULTS, load_config, read_json, write_json


def share():
    from src.duplicates import compare
    from src.run_data import OUT, clean_bill, load_bills
    cfg = load_config()
    d, ids, split = cfg["duplicates"], read_json(RESULTS / "billsum_ids.json"), load_bills(cfg)
    away = set(ids["training_rows_removed"]) | set(ids["validation_rows"])
    used = [clean_bill(s) for i, s in enumerate(split["train"].summary) if i not in away and s]
    test = [clean_bill(split["test"].summary[i]) for i in ids["test_rows"]]
    best, _ = compare(test, used, d["words"], d["common"], processes=4)
    write_json(OUT / "output.json", {"test_rows": ids["test_rows"], "training_summaries": len(used),
                                     "best_share": [round(s, 3) for s, _ in best]})


def numbers(texts, bills):
    """Bills with at least one number that is not in the bill, by kind. One bill can have several kinds."""
    from src.checks import number_not_in_article
    from src.text import words
    count = dict.fromkeys(("any", "year", "second_title_with_a_year_off_by_one", "other_number", "only_list_numbers"), 0)
    flags = size = 0
    for text, bill in zip(texts, bills):
        new = number_not_in_article(text, bill)
        years = [n for n in new if isinstance(n, int) and 1900 <= n <= 2035]
        other = [n for n in new if n not in years and f"({n})" not in text]
        count["any"] += bool(new)
        count["year"] += bool(years)
        # "Long Name Act of 2016 or the SHORT Act of 2017", when the bill says 2016 for both
        count["second_title_with_a_year_off_by_one"] += any(
            re.search(rf"\bor (?:the )?[^.]{{1,80}}?Act of {y}", text) and (f"Act of {y - 1}" in bill or f"Act of {y + 1}" in bill)
            for y in years)
        flags, size = flags + len(new), size + len(words(text))
        count["other_number"] += bool(other)
        count["only_list_numbers"] += bool(new) and not years and not other
    return count | {"numbers_not_in_the_bill": flags, "per_1000_words": round(1000 * flags / size, 2)}


def save():
    from src.evaluate import WORK, read_texts
    from src.reading import parse
    from src.rouge import draws, table
    cfg, out, per = load_config(), read_json(WORK / "bill-memory" / "output.json"), read_json(RESULTS / "billsum_per_bill.json")
    written, rows = read_json(WORK / "finetune" / "output.json"), read_texts(WORK / "data" / "billsum_sample.json.gz")
    texts, notes = [r["text"] for r in rows], parse(RESULTS / "bill_flags_notes.txt")
    assert out["test_rows"] == per["rows"]
    best, near = np.array(out["best_share"]), cfg["duplicates"]["near"]
    after, before = np.array(per["after"]) / 100, np.array(per["before"]) / 100
    result = {"note": "Made after the scores were seen.", "training_summaries": out["training_summaries"],
              "test_summaries_by_share_in_one_training_summary": {f"at_least_{x}": int((best >= x).sum()) for x in (0.1, 0.3, 0.5, 0.8, 1.0)},
              "views": {}}
    for name, keep in {"all bills": best >= 0, "less than half in one training summary": best < near,
                       "at least half in one training summary": best >= near}.items():
        k = np.flatnonzero(keep)
        picks = draws(len(k), cfg["evaluation"]["bootstrap_samples"], cfg["seed"])
        result["views"][name] = {"bills": len(k), "before": table(before[k], picks), "after": table(after[k], picks),
                                 "after_minus_before": table(after[k] - before[k], picks)}
    result["numbers_not_in_the_bill"] = {k: numbers(written[k], texts) for k in ("before", "before_long", "after")} | {
        "reference": numbers([r["reference"] for r in rows], texts)}
    result["reading_of_flagged_bills"] = {"note": "Automatic, not checked by hand. For the fine-tuned model only.", "read": len(notes),
                                          "real_errors": sum(v["verdict"] == "error" for v in notes.values())}
    write_json(RESULTS / "bill_checks.json", result)
    print(result)


if __name__ == "__main__":
    {"share": share, "save": save}[sys.argv[1]]()
