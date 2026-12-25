"""Fixed draws for the automatic reading, and its verdicts.

    python -m src.reading sample   # 40 random summaries with their articles   -> kaggle_work/reading_sample.txt
    python -m src.reading flags    # up to 25 flags of each check, for BART    -> kaggle_work/reading_flags.txt
    python -m src.reading save     # the verdicts in reports/results/*_notes.txt -> reading.json

The two text files hold full articles, so they stay on this computer. No score is shown in them.
"""
import random
import sys

from src.checks import CHECKS, check
from src.data import RESULTS, load_config, read_json, write_json
from src.evaluate import WORK, read_texts
from src.rouge import wilson
from src.text import sentences, words

SAMPLE, FLAGS = 40, 25
TYPES = {"invented", "wrong_name", "wrong_number", "wrong_meaning", "unclear", "notice", "cut"}
VERDICTS = {"error", "ok"}


def load():
    out, rows = read_json(WORK / "test" / "output.json"), read_texts(WORK / "data" / "news_sample.json.gz")
    assert [r["id"] for r in rows] == out["ids"]
    return out, rows


def sample_positions(size):
    return sorted(random.Random(load_config()["seed"]).sample(range(size), SAMPLE))


def flag_positions(out, rows):
    """For each check, the summaries that it flags, in a fixed random order. At most 25 are read."""
    found = [check(s, r["article"]) for s, r in zip(out["main"], rows)]
    picks = {}
    for k in CHECKS:
        have = [i for i, f in enumerate(found) if k in f]
        picks[k] = (len(have), sorted(random.Random(load_config()["seed"]).sample(have, min(FLAGS, len(have)))))
    return picks, found


def closest(sentence, article, count=3):
    """The sentences of the article that share the most words with one sentence of the summary."""
    want, sents = set(words(sentence)), sentences(article)
    best = sorted(range(len(sents)), key=lambda i: -len(want & set(words(sents[i]))))[:count]
    return [sents[i] for i in sorted(best)]


def write_sample():
    out, rows = load()
    parts = []
    for n, i in enumerate(sample_positions(len(rows)), 1):
        seen, article = out["seen_characters"][i], rows[i]["article"]
        text = article if seen >= len(article) else article[:seen] + " [[THE MODEL SAW NOTHING AFTER THIS]] " + article[seen:]
        parts.append(f"### {n} {rows[i]['id']}\nSUMMARY: {out['main'][i]}\nARTICLE: {text}\n")
    (WORK / "reading_sample.txt").write_text("\n".join(parts), encoding="utf-8")


def write_flags():
    out, rows = load()
    picks, found = flag_positions(out, rows)
    parts = []
    for k, (total, positions) in picks.items():
        parts.append(f"## {k}: {total} summaries flagged, {len(positions)} drawn")
        for i in positions:
            flagged = found[i][k]
            hit = [s for s in sentences(out["main"][i]) if any(str(x).split()[0].lower() in s.replace(",", "").lower() for x in flagged)]
            for s in (hit or [out["main"][i]])[:2]:
                parts.append(f"{rows[i]['id'][:8]} {flagged}\n  S: {s}\n" + "\n".join(f"  A: {a}" for a in closest(s, rows[i]["article"])))
    (WORK / "reading_flags.txt").write_text("\n".join(parts), encoding="utf-8")


def parse(path):
    """Lines "key | verdict | type | note". The type and the note are empty when the verdict is ok."""
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            key, verdict, kind, note = (x.strip() for x in line.split("|", 3))
            if verdict not in VERDICTS or (verdict == "error") != (kind in TYPES) or key in result:
                raise ValueError(line)
            result[key] = {"verdict": verdict, "type": kind, "note": note}
    return result


def seen_by_scores(out, notes):
    """ROUGE-2 and MiniCheck on the 40 summaries that were read. Added after the scores."""
    if not (RESULTS / "per_article.json").exists():
        return None
    per, where = read_json(RESULTS / "per_article.json"), {x[:8]: i for i, x in enumerate(out["ids"])}
    limit, result = load_config()["fact_check"]["threshold"], {}
    for verdict in ("error", "ok"):
        rows = [where[k] for k, v in notes.items() if v["verdict"] == verdict]
        result[verdict] = {"summaries": len(rows), "mean_rouge2": round(sum(per["bart"][i][1] for i in rows) / len(rows), 1),
                           "minicheck_flags": sum(min(out["support"]["main"][i]) < limit for i in rows)}
    return result


def save():
    out, rows = load()
    notes, flags = parse(RESULTS / "reading_notes.txt"), parse(RESULTS / "flags_notes.txt")
    ids = [rows[i]["id"] for i in sample_positions(len(rows))]
    assert set(notes) == {x[:8] for x in ids}
    picks, _ = flag_positions(out, rows)
    by_check = {}
    for k, (total, positions) in picks.items():
        keys = [f"{k}:{rows[i]['id'][:8]}" for i in positions]
        by_check[k] = {"flagged": total, "read": len(keys), "real_errors": sum(flags[x]["verdict"] == "error" for x in keys)}
    assert len(flags) == sum(v["read"] for v in by_check.values())
    review = notes | parse(RESULTS / "reading_corrections.txt")
    assert set(review) == set(notes)

    def count(verdicts):
        kinds = sorted({v["type"] for v in verdicts.values() if v["type"]})
        errors = sum(v["verdict"] == "error" for v in verdicts.values())
        return {"read": len(verdicts), "with_an_error": errors, "interval": wilson(errors, len(verdicts)),
                "by_type": {t: sum(v["type"] == t for v in verdicts.values()) for t in kinds}}

    write_json(RESULTS / "reading.json", {
        "note": "An automatic reading, made during an unattended run. No person has checked it.",
        "sample": count(notes), "sample_after_the_review": count(review),
        "flags": by_check, "sample_ids": ids, "do_the_scores_see_it": seen_by_scores(out, review)})
    print(read_json(RESULTS / "reading.json")["sample"], by_check)


if __name__ == "__main__":
    {"sample": write_sample, "flags": write_flags, "save": save}[sys.argv[1]]()
