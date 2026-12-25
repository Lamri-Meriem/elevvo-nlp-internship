"""Read 100 random translations of each model without knowing which model wrote them.

    python -m src.reading blind     # writes data/reading_blind.txt and the hidden key
    python -m src.reading count     # data/reading_notes.txt -> reading.json
    python -m src.reading judge     # 30 translations for a person to judge -> path given as second argument

Format of the notes, one line per text:  <number><A or B> | type:severity:pattern:words ; type:... | reference remark
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.data import CREDIT, RESULTS, ROOT, load_config, read_json, write_json
from src.metrics import Scorer, same_typography, wilson

TYPES = ("name", "negation", "terminology", "word_order", "meaning", "omission", "grammar", "untranslated")
SEVERITY = ("minor", "major")
COUNT = 100
KEY, NOTES = ROOT / "data" / "reading_key.json", ROOT / "data" / "reading_notes.txt"


def rows():
    return [r for r in read_json(RESULTS / "translations.json")["rows"] if r["aligned"]]


def blind():
    if KEY.exists():
        raise SystemExit("The blind file already exists.")
    rng, data = np.random.default_rng(load_config()["seed"] + 1), rows()
    pick = sorted(int(i) for i in rng.choice(len(data), COUNT, replace=False))
    key, lines = [], []
    for n, i in enumerate(pick, 1):
        order = ["main", "second"] if rng.random() < 0.5 else ["second", "main"]
        r = data[i]
        key.append({"number": n, "id": r["id"], "A": order[0], "B": order[1]})
        a, b = (same_typography(r[m]) for m in order)       # the style of quotes would give the model away
        lines += [f"[{n}] EN {r['en']}", f"    REF {r['fr']}", f"    A {a}", "    B = A" if a == b else f"    B {b}"]
    write_json(KEY, key)
    (ROOT / "data" / "reading_blind.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_notes(text):
    """{(number, letter): (errors, remark)}. A wrong type or severity stops the program."""
    out = {}
    for line in filter(None, (x.strip() for x in text.splitlines())):
        head, errors, remark = (line.split("|") + ["", ""])[:3]
        head, found = head.strip(), []
        for e in filter(None, (x.strip() for x in errors.split(";"))):
            kind, severity, pattern, words = (x.strip() for x in e.split(":", 3))
            if kind not in TYPES or severity not in SEVERITY:
                raise ValueError(f"Unknown type or severity in: {line}")
            found.append({"type": kind, "severity": severity, "pattern": pattern, "words": words})
        for letter in head.lstrip("0123456789"):
            place = (int(head.rstrip("AB")), letter)
            if place in out:
                raise ValueError(f"Two notes for {place}")
            out[place] = (found, remark.strip())
    return out


def count():
    key, notes = read_json(KEY), parse_notes(NOTES.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows()}
    assert set(notes) == {(k["number"], x) for k in key for x in "AB"}, "Every text needs one line"
    texts = []
    for k in key:
        r, found = by_id[k["id"]], {k[x]: notes[k["number"], x] for x in "AB"}
        one = {m: Scorer([r[m]], [r["fr"]]).score()["chrf"] for m in ("main", "second")}
        texts.append({"id": k["id"], "en": r["en"], "reference": r["fr"],
                      "reference_remark": next((f[1] for f in found.values() if f[1]), ""),
                      **{m: {"output": r[m], "chrf": round(one[m], 1), "errors": found[m][0]} for m in ("main", "second")}})
    summary, patterns = {}, {}
    for m in ("main", "second"):
        any_error = [bool(t[m]["errors"]) for t in texts]
        major = [any(e["severity"] == "major" for e in t[m]["errors"]) for t in texts]
        summary[m] = {"texts_with_an_error": sum(any_error), "interval": wilson(sum(any_error), len(texts)),
                      "texts_with_a_major_error": sum(major), "major_interval": wilson(sum(major), len(texts)),
                      "by_type": {}}
        for kind in TYPES:
            hit = [t for t in texts if any(e["type"] == kind for e in t[m]["errors"])]
            summary[m]["by_type"][kind] = {
                "texts": len(hit), "interval": wilson(len(hit), len(texts)),
                "major": sum(any(e["type"] == kind and e["severity"] == "major" for e in t[m]["errors"]) for t in hit)}
        groups = defaultdict(list)
        for t in texts:
            for p in {e["pattern"] for e in t[m]["errors"]}:
                groups[p].append(t["id"])
        patterns[m] = {p: ids for p, ids in sorted(groups.items(), key=lambda x: -len(x[1]))}
    write_json(RESULTS / "reading.json", {
        "credit": CREDIT, "note": "A first reading, made during an unattended run and not checked by hand. "
        "The reader did not know which model wrote which text.", "texts": len(texts), "summary": summary, "patterns": patterns,
        "reference_remarks": dict(Counter(t["reference_remark"] for t in texts if t["reference_remark"])), "rows": texts})
    for m in summary:
        print(m, {k: v for k, v in summary[m].items() if k != "by_type"}, {k: v["texts"] for k, v in summary[m]["by_type"].items()})
        print("  ", {p: len(i) for p, i in patterns[m].items()})


def judge(path):
    """30 translations of the main model: 15 with an error in the first reading and 15 without, in random order."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} already exists. It may hold answers, so nothing was changed.")
    data, rng = read_json(RESULTS / "reading.json")["rows"], np.random.default_rng(load_config()["seed"] + 2)
    bad, good = [t for t in data if t["main"]["errors"]], [t for t in data if not t["main"]["errors"]]
    half = min(15, len(bad), len(good))
    pick = [bad[i] for i in rng.choice(len(bad), half, replace=False)] + [good[i] for i in rng.choice(len(good), 30 - half, replace=False)]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    text = ["# 30 translations to judge by hand", "",
            "Model: opus-mt-en-fr. For each one, read the English and the French, then answer. Do not look at the end first.", "",
            "- **Good?** yes / small problem / serious problem",
            "- **Error type:** name, negation, terminology, word order, meaning, omission, grammar, untranslated, or none", ""]
    for n, t in enumerate(pick, 1):
        text += [f"## {n}", "", f"- **English:** {t['en']}", f"- **Translation:** {t['main']['output']}", "",
                 "- Good? ", "- Error type: ", "- Note: ", ""]
    text += ["---", "", "# Stop here until your answers are written", "", "The human translation and the first reading of each text.", ""]
    for n, t in enumerate(pick, 1):
        found = "; ".join(f"{e['type']} ({e['severity']}): {e['words']}" for e in t["main"]["errors"]) or "no error found"
        text += [f"**{n}** (row {t['id']}, chrF {t['main']['chrf']})", f"- Human translation: {t['reference']}", f"- First reading: {found}", ""]
    text += [CREDIT]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"blind": blind, "count": count}[sys.argv[1]]() if sys.argv[1] != "judge" else judge(sys.argv[2])
