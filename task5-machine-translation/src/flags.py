"""Automatic reading of the flags, one by one: how many are real errors? No person has checked it.

    python -m src.flags list CHECK,CHECK    # print the flags to read (at most 20 per check and model, fixed draw)
    python -m src.flags save                # reports/results/flags_notes.json (verdicts) -> flags_read.json
"""
import sys

import numpy as np

from src.checks import applies, check
from src.data import RESULTS, load_config, read_json, write_json
from src.metrics import same_typography

MODELS, CAP = ("main", "second"), 20


def picked(cfg):
    """{check: {model: [(row, what was found)]}}, the same draw every time and for any order of the checks."""
    rows = [r for r in read_json(RESULTS / "translations.json")["rows"] if r["aligned"]]
    ok = [applies(r["en"], r["fr"]) for r in rows]
    found = {m: [check(r["en"], r[m], r["fr"]) for r in rows] for m in MODELS}
    out = {}
    for k in read_json(RESULTS / "checks.json")["checks"]:
        if k == "far_meaning":           # comes from LaBSE, not from the text
            cut = read_json(RESULTS / "translations.json")["alignment_cutoff"]
            out[k] = {m: [(r, r["similarity_" + m]) for r in rows if r["similarity_" + m] <= cut] for m in MODELS}
            continue
        out[k] = {}
        for m in MODELS:
            hits = [i for i, f in enumerate(found[m]) if f.get(k) and ok[i].get(k, True)]
            if len(hits) > CAP:
                hits = sorted(np.random.default_rng(cfg["seed"]).choice(hits, CAP, replace=False))
            out[k][m] = [(rows[i], found[m][i][k]) for i in hits]
    return out


def show(flags, names, width=330):
    for k in names:
        print("=====", k, {m: len(v) for m, v in flags[k].items()})
        by_row = {}
        for m in MODELS:
            for r, what in flags[k][m]:
                by_row.setdefault(r["id"], (r, []))[1].append((m, what))
        for i, (r, hits) in by_row.items():
            print(f"[{i}] EN {same_typography(r['en'])[:width]}")
            for m, what in hits:
                print("   ", m[0].upper(), what, "|", same_typography(r[m])[:width])


def save(flags):
    notes, out = read_json(RESULTS / "flags_notes.json"), {}
    for k, by_model in flags.items():
        out[k] = {}
        for m in MODELS:
            real, ids = notes["real"].get(k, {}).get(m, {}), [r["id"] for r, _ in by_model[m]]
            assert all(int(i) in ids for i in real), (k, m, "a verdict on a row that was not flagged", set(map(int, real)) - set(ids))
            out[k][m] = {"read": len(ids), "real": len(real), "real_errors": real}
    write_json(RESULTS / "flags_read.json", {"note": notes["note"], "checks": out})
    for k, v in out.items():
        print(f"{k:24}", *(f"{m}: {v[m]['real']} of {v[m]['read']}" for m in MODELS), sep="  ")


if __name__ == "__main__":
    flags = picked(load_config())
    show(flags, sys.argv[2].split(",")) if sys.argv[1] == "list" else save(flags)
