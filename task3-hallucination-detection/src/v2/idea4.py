"""Idea 4, MiniCheck on Kaggle (docs/v2-idea4-plan.md). The laptop side:

    python -m src.v2.idea4 export <folder>   # claims to upload: no labels, no new test
    python -m src.v2.idea4 check <folder>    # do the Kaggle checks pass?
    python -m src.v2.idea4 results <folder>  # metrics from the downloaded scores
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import LengthOnly, NotCopied, TfidfClassifier
from src.data import ROOT
from src.metrics import _auroc, choose_threshold, interval
from src.v2.compare import Results, clearly_higher, clearly_lower
from src.v2.data import CONFIG, FOLDER, load_dev, short_yes_no
from src.v2.models import folds, nli_scores, sentences

RESULT_FILE = ROOT / "reports" / "v2" / "idea4.json"
CARD_SCORES = (0.9805923700332642, 0.007121307775378227)
MAX_GPU_HOURS = 4


def no_model():
    raise RuntimeError("the small NLI scores should already be saved on this laptop")


def sets():
    """The four sets of answers, in a fixed order."""
    val, train = load_dev("validation"), load_dev("train")
    return {"validation": val, "train_hard": train[train.hard].reset_index(drop=True),
            "validation_short": short_yes_no(val), "train_short": short_yes_no(train)}


def claims():
    """Every answer to score. claim_id is a random number, so the order hides the label."""
    rows = pd.concat([part.assign(set=name, claim=sentences(part, "template"))
                      for name, part in sets().items()], ignore_index=True)
    rng = np.random.default_rng(CONFIG["seed"])
    rows["claim_id"] = rng.permutation(len(rows))
    rows["match_check"] = rows.index.isin(rng.choice(np.flatnonzero(rows["set"] == "validation"), 200, replace=False))
    rows["speed_check"] = rows.index.isin(rng.choice(len(rows), 100, replace=False))
    return rows


def upload_table(rows):
    return (rows[["claim_id", "evidence", "claim", "match_check", "speed_check"]]
            .sort_values("claim_id").reset_index(drop=True))


def check(folder):
    """The three checks of the plan. Returns the numbers and whether the full run may start."""
    got = json.loads((folder / "check.json").read_text())
    rows = claims()
    small = pd.read_csv(folder / "small_nli.csv").set_index("claim_id").score
    val = rows[rows["set"] == "validation"]
    laptop = pd.Series(nli_scores(no_model, val, "template"), val.claim_id)
    gap = (small - laptop.loc[small.index]).abs()
    card = [abs(a - b) for a, b in zip(got["card_scores"], CARD_SCORES)]
    hours = (got["seconds_so_far"] + got["load_seconds"] + 120
             + len(rows) * got["seconds_per_claim"]) / 3600
    out = {"compared": len(gap), "mean_gap": gap.mean(), "largest_gap": gap.max(),
           "scores_match": bool(len(gap) == 200 and gap.mean() <= 0.001 and gap.max() <= 0.01),
           "card_gaps": card, "card_matches": max(card) <= 0.01,
           "valid_values": got["valid_values"], "seconds_per_claim": got["seconds_per_claim"],
           "expected_gpu_hours": hours, "versions": got["versions"]}
    out["may_run"] = bool(out["scores_match"] and out["card_matches"] and out["valid_values"]
                          and hours < MAX_GPU_HOURS)
    return out


def out_of_fold_tfidf(train, short):
    """TF-IDF scores for training answers and their one-word versions, always from a model
    that never saw the record or its linked records."""
    full, cut = np.full(len(train), np.nan), np.full(len(short), np.nan)
    for fit, held in folds(train):
        model = TfidfClassifier(evidence=True).fit(train.iloc[fit])
        full[held] = model.score(train.iloc[held], "answer")
        mine = short.group_id.isin(set(train.group_id.iloc[held])).to_numpy()
        cut[mine] = model.score(short[mine], "answer")
    return full, cut


def balanced_auroc(short, scores):
    """Average AUROC over records where yes is right and records where no is right."""
    y, s = short.label.to_numpy(), np.asarray(scores, float)
    yes_right = ((short.answer == "yes") == (short.label == 0)).to_numpy()
    ids, index = np.unique(short.group_id, return_inverse=True)

    def value(weights):
        return np.mean([_auroc(y[m], s[m], weights[m]) for m in (yes_right, ~yes_right)])

    draws = np.random.default_rng(CONFIG["seed"]).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), CONFIG["bootstrap_samples"])
    return {"balanced_auroc": value(np.ones(len(y))), "ci": interval([value(d[index]) for d in draws]),
            "records": len(y) // 2, "yes_is_right": int(yes_right.sum()) // 2}


def beats_guessing(train, validation, metric):
    ci = train["ci"][metric] if isinstance(train["ci"], dict) else train["ci"]
    return bool(ci[0] > 0.5 and validation[metric] > 0.5)


def results(folder):
    rows = claims()
    support = pd.read_csv(folder / "minicheck.csv").set_index("claim_id").support
    if sorted(support.index) != sorted(rows.claim_id) or not support.between(0, 1).all():
        raise ValueError("the downloaded scores are not complete")
    rows["minicheck"] = 1 - support.loc[rows.claim_id].to_numpy()
    part = {name: rows[rows["set"] == name].reset_index(drop=True) for name in rows["set"].unique()}

    train = load_dev("train")
    final = TfidfClassifier(evidence=True).fit(train)
    full, train_short = out_of_fold_tfidf(train, part["train_short"])
    tfidf = {"validation": final.score(part["validation"], "answer"),
             "validation_short": final.score(part["validation_short"], "answer"),
             "train_hard": full[train.hard], "train_short": train_short}
    small = pd.Series(nli_scores(no_model, train, "template"))[train.hard]
    small = {"validation": nli_scores(no_model, part["validation"], "template"),
             "validation_short": nli_scores(no_model, part["validation_short"], "template"),
             "train_hard": small.to_numpy(),
             "train_short": nli_scores(no_model, part["train_short"], "template")}

    def models(name):
        p = part[name]
        return {"minicheck": p.minicheck, "tfidf_classifier": tfidf[name],
                "length_only": LengthOnly().score(p, "answer"),
                "not_copied_rule": NotCopied().score(p, "answer"), "nli_template": small[name]}

    out = {}
    hard_views = {"hard": "hard", "copied": "hard_copied", "yes_no": "hard_yes_no"}
    kept = {}
    for name in ("validation", "train_hard"):
        r = Results(part[name], hard_views)
        for model, scores in models(name).items():
            r.add(model, scores, None)
        kept[name] = r
        out[name] = {m: r.table(m) for m in models(name)}
        out[name]["minicheck_minus_length_copied"] = r.difference("minicheck", "length_only", "copied", "auroc")
    for name in ("validation_short", "train_short"):
        plain = Results(part[name], {"short": None})
        out[name] = {}
        for model, scores in models(name).items():
            plain.add(model, scores, None)
            out[name][model] = {**balanced_auroc(part[name], scores),
                                "auroc": plain.table(model)["short"]["auroc"]}

    # All validation records, with the 90% precision threshold
    val, everything = part["validation"], Results(part["validation"], {"all": None, "hard": "hard"})
    out["thresholds"] = {}
    for model, scores in models("validation").items():
        t = choose_threshold(val.label, scores, CONFIG["min_precision"]["rule90"])
        out["thresholds"][model] = t
        everything.add(model, scores, t)
    out["all_validation"] = {m: everything.table(m) for m in out["thresholds"]}
    cost = everything.difference("minicheck", "not_copied_rule", "all", f"cost{CONFIG['miss_cost']}")
    copied = beats_guessing(out["train_hard"]["minicheck"]["copied"], out["validation"]["minicheck"]["copied"], "auroc")
    short = beats_guessing(out["train_short"]["minicheck"], out["validation_short"]["minicheck"], "balanced_auroc")
    out["rule"] = {"beats_guessing_copied": copied, "beats_guessing_short_yes_no": short,
                   "idea4_succeeds": copied and short,
                   "cost_minicheck_minus_not_copied": cost,
                   "auroc_minicheck_minus_small_nli": everything.difference("minicheck", "nli_template", "all", "auroc"),
                   "not_copied_still_wins": clearly_higher(cost), "minicheck_wins": clearly_lower(cost)}
    return out


def main(command, folder):
    folder = Path(folder)
    if command == "export":
        folder.mkdir(parents=True, exist_ok=True)
        table = upload_table(claims())
        table.to_parquet(folder / "claims.parquet", index=False)
        print(len(table), "claims, columns:", list(table.columns))
    elif command == "check":
        out = check(folder)
        (FOLDER / "idea4_check.json").write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out, indent=1, default=float))
    else:
        out = results(folder)
        checks = FOLDER / "idea4_check.json"
        out["checks"] = json.loads(checks.read_text()) if checks.exists() else None
        RESULT_FILE.write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out["rule"], indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:3])
