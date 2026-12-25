"""Run the three ideas on validation, in order:  python -m src.v2.validate

The success rules are fixed in docs/v2-plan.md, section 7. Never opens the new test set.
"""
import functools
import json
import time

import numpy as np
import pandas as pd

from src.baselines import LengthOnly, NotCopied, TfidfClassifier
from src.data import ROOT
from src.evaluation import load_scores
from src.metrics import choose_threshold
from src.v2.compare import COSTS, Results, clearly_higher, clearly_lower
from src.v2.data import CONFIG, load_dev, short_yes_no
from src.v2.models import Combined, nested_scores, nli_scores, out_of_fold

RESULT_FILE = ROOT / "reports" / "v2" / "validation.json"
COST = f"cost{CONFIG['miss_cost']}"
# simplest first, as written in the plan
SIMPLEST_FIRST = ["length_only", "not_copied_rule", "tfidf_answer_only", "tfidf_classifier",
                  "combined_copying", "nli", "combined_copying_nli"]


@functools.cache
def load_nli():
    from src.nli import Nli
    return Nli()


def thresholds(rows, scores):
    if set(rows.split) != {"validation"}:
        raise ValueError("thresholds may only be chosen on validation")
    return {rule: choose_threshold(rows.label, scores, p) for rule, p in CONFIG["min_precision"].items()}


def idea1(results):
    d = {v: results.difference("tfidf_classifier@rule90", "tfidf_classifier@rule70", v, COST)
         for v in ("all", "hard")}
    return {"cost_90_minus_70": d, "succeeds": clearly_lower(d["all"]) and not clearly_higher(d["hard"])}


def idea2(results):
    d = {v: results.difference("nli_template@rule90", "nli_question_answer@rule90", v, "auroc")
         for v in ("all", "hard")}
    return {"auroc_template_minus_v1": d,
            "succeeds": (clearly_higher(d["all"]) and d["all"]["difference"] >= CONFIG["nli_min_gain"]
                         and not clearly_lower(d["hard"]))}


def idea3(results):
    nli = results.difference("combined_copying_nli@rule90", "combined_copying@rule90", "hard", "auroc")
    chosen = "combined_copying_nli" if clearly_higher(nli) else "combined_copying"
    out = {"nli_gain_auroc_hard": nli, "nli_kept": clearly_higher(nli), "combined_model": chosen}
    for model in ("combined_copying", "combined_copying_nli"):
        out[model] = {f"cost_minus_{b}": {v: results.difference(f"{model}@rule90", f"{b}@rule90", v, COST)
                                          for v in ("all", "hard")}
                      for b in ("tfidf_classifier", "not_copied_rule")}
    out["succeeds"] = all(clearly_lower(d) for pair in out[chosen].values() for d in pair.values())
    return out


def final_choice(results, found, nli_name, combined):
    """Lowest cost with at least 90% precision. A simpler model wins unless clearly worse."""
    dropped = {"combined_copying", "combined_copying_nli"} - {combined}
    models = [nli_name if m == "nli" else m for m in SIMPLEST_FIRST if m not in dropped]
    models = [m for m in models if found[m]["rule90"] is not None]
    cost = {m: results.saved[f"{m}@rule90", "all"][0][COST] for m in models}
    best = min(models, key=cost.get)
    for m in models[:models.index(best) + 1]:
        if m == best or not clearly_higher(results.difference(f"{m}@rule90", f"{best}@rule90", "all", COST)):
            return {"model": m, "threshold": found[m]["rule90"], "lowest_cost": best, "costs": cost}


def main():
    start, seconds = time.time(), {}
    train, val = load_dev("train"), load_dev("validation")
    short = short_yes_no(val)
    results, found, scores, on_short = Results(val), {}, {}, {}
    out = {"records": {"train": train.record_id.nunique(), "validation": val.record_id.nunique()}}

    def add(name, values, short_values=None):
        scores[name], found[name] = values, thresholds(val, values)
        for rule, t in found[name].items():
            results.add(f"{name}@{rule}", values, t)
        if short_values is not None:
            on_short[name] = short_values

    def save():
        out["thresholds"] = found
        out["models"] = {name: results.table(name) for name in dict.fromkeys(k for k, _ in results.saved)}
        out["seconds"] = seconds
        RESULT_FILE.write_text(json.dumps(out, indent=1, default=float))

    def timed(name, make):
        t = time.time()
        value = make()
        seconds[name] = time.time() - t
        print(f"{name}: {seconds[name]:.0f}s", flush=True)
        return value

    # Idea 1, with the simple models
    for name, make in (("length_only", LengthOnly), ("not_copied_rule", NotCopied),
                       ("tfidf_answer_only", lambda: TfidfClassifier(evidence=False)),
                       ("tfidf_classifier", lambda: TfidfClassifier(evidence=True))):
        model = timed(name, lambda: make().fit(train))
        add(name, model.score(val, "answer"), model.score(short, "answer"))
    out["idea1"] = idea1(results)
    save()
    print("idea 1:", out["idea1"], flush=True)

    # Idea 2: version 1's own validation scores against the template
    old = load_scores("validation", "nli_question_answer")
    if not (old.record_id.equals(val.record_id) and old.label.equals(val.label)):
        raise ValueError("version 1 scores are not in the same order")
    score_short = lambda kind: nli_scores(load_nli, short, kind)
    add("nli_question_answer", old.answer.to_numpy(float), score_short("question_answer"))
    add("nli_template", timed("nli_template_validation", lambda: nli_scores(load_nli, val, "template")),
        score_short("template"))
    out["idea2"] = idea2(results)
    hard = val[val.hard].reset_index(drop=True)
    control = Results(hard, {"hard": None})
    control.add("template", scores["nli_template"][val.hard], None)
    control.add("with_stop", scores["nli_question_answer"][val.hard], None)
    control.add("no_stop", nli_scores(load_nli, hard, "question_answer_no_stop"), None)
    out["idea2"]["hard_no_stop_control"] = {
        "auroc": {n: control.table(n)["hard"] for n in ("with_stop", "no_stop", "template")},
        "no_stop_minus_with_stop": control.difference("no_stop", "with_stop", "hard", "auroc"),
        "template_minus_no_stop": control.difference("template", "no_stop", "hard", "auroc")}
    save()
    print("idea 2:", out["idea2"], flush=True)

    # Idea 3: learned from out-of-fold TF-IDF scores only
    kind = "template" if out["idea2"]["succeeds"] else "question_answer"
    out["nli_input_for_combined"] = kind
    nli_name = f"nli_{kind}"
    nli_train = timed("nli_training", lambda: nli_scores(load_nli, train, kind))
    oof = timed("tfidf_out_of_fold", lambda: out_of_fold(train))
    weights = {}
    for name, use_nli in (("combined_copying", False), ("combined_copying_nli", True)):
        model = Combined(use_nli).fit(train, oof, nli_train)
        weights[name] = dict(zip(("tfidf", "copied", "nli"), model.model.coef_[0]))
        add(name, model.score(val, scores["tfidf_classifier"], scores[nli_name]),
            model.score(short, on_short["tfidf_classifier"], on_short[nli_name]))
    out["combined_weights"] = weights
    out["idea3"] = idea3(results)
    out["final_choice"] = final_choice(results, found, nli_name, out["idea3"]["combined_model"])
    save()
    print("idea 3:", out["idea3"], "\nfinal choice:", out["final_choice"], flush=True)

    # For information only
    small = Results(short, {"short": None})
    for name, values in on_short.items():
        small.add(name, values, None)
    out["short_yes_no"] = {name: small.table(name)["short"] for name in on_short}
    nested = timed("nested_copied_cases", lambda: nested_scores(train, nli_train))
    nested.update(nli=nli_train, not_copied_rule=NotCopied().score(train, "answer"),
                  length_only=LengthOnly().score(train, "answer"))
    same = {"nli": nli_name}
    both = pd.concat([train[train.hard_copied], val[val.hard_copied]], ignore_index=True)
    extra = Results(both, {"copied": None})
    for name, values in nested.items():
        extra.add(name, np.concatenate([values[train.hard_copied],
                                        scores[same.get(name, name)][val.hard_copied]]), None)
    out["copied_train_and_validation"] = {name: extra.table(name)["copied"] for name in nested}
    seconds["total"] = time.time() - start
    save()

    from src.tracking import trackio
    for name in found:
        trackio.init(project=CONFIG["tracking_project"], name=f"{name}-validation", embed=False,
                     config={"seed": CONFIG["seed"], "model": name, "split": "validation"},
                     auto_log_cpu=False, auto_log_gpu=False)
        trackio.log({f"{rule}/{view}/{k}": v for rule in CONFIG["min_precision"]
                     for view, m in out["models"][f"{name}@{rule}"].items()
                     for k, v in m.items() if k not in ("ci", "records")})
        trackio.finish()
    print("costs shown:", COSTS, "| total seconds:", round(seconds["total"]))


if __name__ == "__main__":
    main()
