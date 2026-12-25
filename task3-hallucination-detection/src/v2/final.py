"""The single version 2 run on the new test set (docs/v2-freeze.md).

    python -m src.v2.final freeze            # copy the validation thresholds into one file
    python -m src.v2.final rehearse          # on validation: must repeat the saved results
    python -m src.v2.final export <folder>   # after the freeze: claims for MiniCheck, no labels
    python -m src.v2.final nli               # after the freeze: small NLI scores, on the laptop
    python -m src.v2.final test <folder>     # once only: every metric
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import NotCopied, TfidfClassifier
from src.data import ROOT
from src.v2.compare import Results, clearly_higher, clearly_lower
from src.v2.data import CONFIG, FOLDER, NEW_TEST_FILE, load_dev, short_yes_no
from src.v2.idea4 import balanced_auroc, claims as idea4_claims, no_model
from src.v2.models import nli_scores, sentences

REPORTS = ROOT / "reports" / "v2"
FROZEN_FILE, RESULT_FILE = REPORTS / "frozen.json", REPORTS / "final_test.json"
COST = f"cost{CONFIG['miss_cost']}"
MAIN = "not_copied_rule"
COMPARED = ["tfidf_classifier@rule70", "tfidf_classifier@rule90", "nli_template", "minicheck"]
VIEWS = {"all": "main_part", "hard": "hard", "copied": "hard_copied", "yes_no": "hard_yes_no",
         "similar_length": "main_similar"}


def read(name):
    return json.loads((REPORTS / name).read_text())


def thresholds_from_validation():
    old, new = read("validation.json")["thresholds"], read("idea4.json")["thresholds"]
    return {MAIN: old[MAIN]["rule90"], "tfidf_classifier@rule70": old["tfidf_classifier"]["rule70"],
            "tfidf_classifier@rule90": old["tfidf_classifier"]["rule90"],
            "nli_template": old["nli_template"]["rule90"], "minicheck": new["minicheck"]}


def check_ready():
    """Refuse to run twice, or before the freeze is committed."""
    if RESULT_FILE.exists():
        raise SystemExit("The new test set was already used. It is used once only.")
    changed = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.strip()
    if changed:
        raise SystemExit(f"Commit the final choices first:\n{changed}")
    if read("frozen.json")["thresholds"] != thresholds_from_validation():
        raise SystemExit("The frozen thresholds are not the validation ones")


def prepare(rows):
    rows = rows.reset_index(drop=True)
    rows["main_part"] = rows.main_part.astype(bool)
    rows["main_similar"] = rows.main_part & rows.similar_length
    return rows, short_yes_no(rows)


def to_score(rows, short):
    """Claims for MiniCheck. The random claim_id hides the label."""
    table = pd.concat([rows.assign(set="full"), short.assign(set="short")], ignore_index=True)
    table["claim"] = sentences(table, "template")
    table["claim_id"] = np.random.default_rng(CONFIG["seed"]).permutation(len(table))
    return table


def evaluate(rows, short, minicheck, minicheck_short, load_nli):
    """All metrics of the plan, from scores and frozen thresholds."""
    frozen = read("frozen.json")["thresholds"]
    tfidf = TfidfClassifier(evidence=True).fit(load_dev("train"))
    scores = {MAIN: NotCopied().score(rows, "answer"), "tfidf_classifier": tfidf.score(rows, "answer"),
              "nli_template": nli_scores(load_nli, rows, "template"), "minicheck": minicheck}
    on_short = {MAIN: NotCopied().score(short, "answer"), "tfidf_classifier": tfidf.score(short, "answer"),
                "nli_template": nli_scores(load_nli, short, "template"), "minicheck": minicheck_short}
    r = Results(rows, VIEWS)
    for name, threshold in frozen.items():
        r.add(name, scores[name.split("@")[0]], threshold)
    out = {"thresholds": frozen, "models": {name: r.table(name) for name in frozen}}
    views = ("all", "hard")
    out["cost_not_copied_minus"] = {m: {v: r.difference(MAIN, m, v, COST) for v in views} for m in COMPARED}
    out["cost_tfidf_90_minus_70"] = {v: r.difference(COMPARED[1], COMPARED[0], v, COST) for v in views}
    out["auroc_minicheck_minus_small_nli"] = {v: r.difference("minicheck", "nli_template", v, "auroc") for v in views}
    out["short_yes_no"] = {m: balanced_auroc(short, s) for m, s in on_short.items()}
    out["answers"] = {
        "main_rule_has_lowest_cost": all(clearly_lower(out["cost_not_copied_minus"][m]["all"]) for m in COMPARED),
        "idea1_repeats": (clearly_lower(out["cost_tfidf_90_minus_70"]["all"])
                          and not clearly_higher(out["cost_tfidf_90_minus_70"]["hard"])),
        "minicheck_beats_guessing_short": out["short_yes_no"]["minicheck"]["ci"][0] > 0.5}
    return out, scores


def rehearse():
    """The same code on validation. Every number must equal the saved validation results."""
    rows, short = prepare(load_dev("validation").assign(main_part=True))
    done = idea4_claims()
    support = pd.read_csv(FOLDER / "minicheck.csv").set_index("claim_id").support
    mini = {s: 1 - support.loc[done.claim_id[done["set"] == s]].to_numpy() for s in ("validation", "validation_short")}
    out, _ = evaluate(rows, short, mini["validation"], mini["validation_short"], no_model)
    old, four = read("validation.json")["models"], read("idea4.json")
    saved = {MAIN: old["not_copied_rule@rule90"], "nli_template": old["nli_template@rule90"],
             "minicheck": four["all_validation"]["minicheck"], **{m: old[m] for m in COMPARED[:2]}}
    for name, before in saved.items():
        for view in ("all", "hard"):
            now = out["models"][name][view]
            same = all(np.isclose(now[k], before[view][k]) for k in ("precision", "recall", "f1", "auroc", COST))
            if not same or not np.allclose(now["ci"][COST], before[view]["ci"][COST]):
                raise SystemExit(f"{name}, {view}: the rehearsal does not repeat the saved results")
    if not np.isclose(out["short_yes_no"]["minicheck"]["balanced_auroc"],
                      four["validation_short"]["minicheck"]["balanced_auroc"]):
        raise SystemExit("the short yes/no check does not repeat")
    json.dumps(out, default=float)
    return "the rehearsal repeats every saved validation result"


def load_new_test():
    check_ready()
    return prepare(pd.read_parquet(NEW_TEST_FILE))


def small_nli():
    from src.nli import Nli
    model = []
    return lambda: model[0] if model else (model.append(Nli()), model[0])[1]


def test(folder):
    rows, short = load_new_test()
    table = to_score(rows, short)
    support = pd.read_csv(folder / "minicheck.csv").set_index("claim_id").support
    if sorted(support.index) != sorted(table.claim_id) or not support.between(0, 1).all():
        raise SystemExit("the MiniCheck scores are not complete")
    mini = pd.Series(1 - support.loc[table.claim_id].to_numpy())
    full = (table["set"] == "full").to_numpy()
    out, scores = evaluate(rows, short, mini[full].to_numpy(), mini[~full].to_numpy(), no_model)
    rows[["record_id", "label"]].assign(**scores).to_parquet(FOLDER / "new_test_scores.parquet", index=False)
    RESULT_FILE.write_text(json.dumps(out, indent=1, default=float))
    return json.dumps(out["answers"], default=float)


if __name__ == "__main__":
    command, folder = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if command == "freeze":
        FROZEN_FILE.write_text(json.dumps({"main_model": MAIN, "compared_with": COMPARED,
                                           "thresholds": thresholds_from_validation()}, indent=1))
        print(FROZEN_FILE.read_text())
    elif command == "rehearse":
        print(rehearse())
    elif command == "export":
        table = to_score(*load_new_test())[["claim_id", "evidence", "claim"]].sort_values("claim_id")
        folder.mkdir(parents=True, exist_ok=True)
        table.to_parquet(folder / "claims.parquet", index=False)
        print(len(table), "claims, columns:", list(table.columns))
    elif command == "nli":
        rows, short = load_new_test()
        load = small_nli()
        print(len(nli_scores(load, rows, "template")) + len(nli_scores(load, short, "template")), "answers scored")
    elif command == "test":
        print(test(folder))
    else:
        raise SystemExit(__doc__)
