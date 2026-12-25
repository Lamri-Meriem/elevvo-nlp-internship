"""Opinion articles: does BART give them to a writer that the article never names? Made after the scores were seen.

    python -m src.writers    # -> reports/results/writers.json

A writer = a word that is not in the article (check name_not_in_article), written as "Name:" or "says / writes First Name".
The human summary often names the real writer, so it shows if BART's name is right. No GPU, a few seconds.
"""
import re
from collections import Counter

from src.checks import check
from src.data import RESULTS, write_json
from src.reading import load


# Human summaries that name the writer in another way than the rule. Found in an automatic reading, not checked by hand.
READ = {"5ddf9c68": "Ghitis", "45e8d925": "Miller", "42bcce7a": "LZ"}


def writer(summary, article):
    """The family name of the writer given by the summary, or None."""
    new = check(summary, article).get("name_not_in_article", [])
    found = re.findall(r"([A-Z]\w+):", summary) + re.findall(r"(?:says|writes) [A-Z]\w+ ([A-Z]\w+)", summary)
    return next((n for n in found if n in new), None)


def main():
    out, rows = load()
    cases = []
    for summary, row in zip(out["main"], rows):
        name = writer(summary, row["article"])
        if name:
            human = writer(row["reference"], row["article"]) or READ.get(row["id"][:8])
            verdict = "no writer in the human summary" if human is None else "same writer" if human == name else "another writer"
            cases.append({"id": row["id"], "bart": name, "human_summary": human, "verdict": verdict})
    write_json(RESULTS / "writers.json", {
        "note": "Made after the scores were seen. Only names that are missing in the article are counted.",
        "summaries": len(rows), "bart_names_a_writer": len(cases),
        "verdicts": dict(Counter(c["verdict"] for c in cases)), "names": dict(Counter(c["bart"] for c in cases).most_common()),
        "cases": cases})
    print(len(cases), Counter(c["verdict"] for c in cases))


if __name__ == "__main__":
    main()
