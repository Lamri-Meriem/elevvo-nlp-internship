"""Wrong-evidence test for MiniCheck (docs/v2-wrong-evidence-plan.md).

    python -m src.v2.wrong_evidence export <folder>   # claims to upload, without labels
    python -m src.v2.wrong_evidence results <folder>  # metrics from the downloaded scores
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT
from src.metrics import _auroc, interval
from src.v2.data import CONFIG, FOLDER, load_dev
from src.v2.idea4 import claims as idea4_claims

RESULT_FILE = ROOT / "reports" / "v2" / "wrong_evidence.json"
SWAPS = 5


def cases():
    """The hard cases of idea 4: copied, and short yes/no, with their claim_id there."""
    rows = idea4_claims().rename(columns={"claim_id": "real_id"})
    short = rows["set"].isin(["train_short", "validation_short"])
    keep = rows[short | rows.hard_copied & rows["set"].isin(["train_hard", "validation"])].copy()
    keep["check"] = np.where(short[keep.index], "short", "copied")
    keep["split"] = np.where(keep["set"].str.startswith("train"), "train", "validation")
    return keep.reset_index(drop=True)


def claims():
    """Every hard case with five wrong evidences. The random claim_id hides the label."""
    from src.experiments import wrong_evidence
    rows, parts = cases(), []
    for swap in range(SWAPS):
        wrong = {}
        for split in ("train", "validation"):
            all_rows = load_dev(split)
            wrong.update(zip(all_rows.record_id, wrong_evidence(all_rows, CONFIG["seed"] + swap)))
        parts.append(rows.assign(swap=swap, evidence=rows.record_id.map(wrong)))
    out = pd.concat(parts, ignore_index=True)
    out["claim_id"] = np.random.default_rng(CONFIG["seed"]).permutation(len(out))
    return out


def compare(rows, real, wrong, balanced):
    """Score with the right evidence, with the wrong one (average of the swaps), and the fall."""
    y = rows.label.to_numpy()
    yes_right = ((rows.answer == "yes") == (rows.label == 0)).to_numpy()
    halves = (yes_right, ~yes_right) if balanced else (np.ones(len(y), bool),)
    ids, index = np.unique(rows.group_id, return_inverse=True)

    def values(w):
        auroc = lambda s: np.mean([_auroc(y[m], s[m], w[m]) for m in halves])
        r, f = auroc(real), np.mean([auroc(s) for s in wrong])
        return r, f, r - f

    draws = np.random.default_rng(CONFIG["seed"]).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), CONFIG["bootstrap_samples"])
    point, samples = values(np.ones(len(y))), np.array([values(d[index]) for d in draws])
    names = ("right_evidence", "wrong_evidence", "fall")
    out = {n: {"value": float(p), "ci": interval(samples[:, i])} for i, (n, p) in enumerate(zip(names, point))}
    support = lambda s: {n: float(1 - s[..., y == k].mean()) for k, n in ((0, "right_answers"), (1, "wrong_answers"))}
    return {**out, "records": len(y) // 2, "each_swap": [
        float(np.mean([_auroc(y[m], s[m], np.ones(m.sum())) for m in halves])) for s in wrong],
            "average_support": {"right_evidence": support(real), "wrong_evidence": support(wrong)}}


def verdict(train, validation):
    """The rule fixed in the plan."""
    if train["fall"]["ci"][0] <= 0:
        return "not supported"
    wrong = train["wrong_evidence"]
    close = 0.45 <= wrong["value"] <= 0.55 and wrong["ci"][0] <= 0.5 <= wrong["ci"][1]
    return "supported" if close and validation["fall"]["value"] > 0 else "partly supported"


def results(folder):
    rows = claims()
    support = pd.read_csv(folder / "minicheck.csv").set_index("claim_id").support
    if sorted(support.index) != sorted(rows.claim_id) or not support.between(0, 1).all():
        raise ValueError("the downloaded scores are not complete")
    rows["score"] = 1 - support.loc[rows.claim_id].to_numpy()
    first = pd.read_csv(FOLDER / "minicheck.csv").set_index("claim_id").support
    out = {}
    for split in ("train", "validation"):
        for check in ("short", "copied"):
            part = rows[(rows.split == split) & (rows.check == check)]
            wrong = np.array([part[part.swap == k].score for k in range(SWAPS)])
            one = part[part.swap == 0].reset_index(drop=True)
            out[f"{split}_{check}"] = compare(one, 1 - first.loc[one.real_id].to_numpy(), wrong, check == "short")
    out["verdict"] = verdict(out["train_short"], out["validation_short"])
    return out


def main(command, folder):
    folder = Path(folder)
    if command == "export":
        folder.mkdir(parents=True, exist_ok=True)
        table = claims()[["claim_id", "evidence", "claim"]].sort_values("claim_id")
        table.to_parquet(folder / "claims.parquet", index=False)
        print(len(table), "claims, columns:", list(table.columns))
    else:
        out = results(folder)
        RESULT_FILE.write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:3])
