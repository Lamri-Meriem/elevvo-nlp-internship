"""Kaggle job 1: draw the samples, look for duplicates, and measure what does not fit in the model. No summary, no score."""
import gzip
import html
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from src.data import (ROOT, clean, clean_article, clean_reference, download, draw, load_config, load_split, write_json)
from src.duplicates import compare

OUT = Path(os.environ.get("OUTPUT_DIR", ROOT / "output"))


def clean_bill(text):
    """Line breaks and spaces, HTML codes, and the `` '' quotes of the source."""
    return clean(html.unescape(text).replace("``", '"').replace("''", '"'))


def load_bills(cfg):
    import pandas as pd
    b = cfg["billsum"]
    return {s: pd.read_parquet(download(b["dataset"], b["revision"], f"data/{s}-00000-of-00001.parquet"))
            for s in ("train", "test")}


def describe(values):
    v = np.array(values)
    return {"mean": round(float(v.mean()), 1)} | {f"p{p}": int(np.percentile(v, p)) for p in (5, 25, 50, 75, 95, 100)}


def save_texts(name, rows):
    with gzip.open(OUT / name, "wt", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


def token_counts(tokenizer, texts):
    return [len(x) for k in range(0, len(texts), 500) for x in tokenizer(texts[k:k + 500]).input_ids]


def shares(best):
    v = [s for s, _ in best]
    return {f"at_least_{t}": sum(x >= t for x in v) for t in (0.1, 0.3, 0.5, 0.8, 1.0)}


def news(cfg, tokenizer):
    split = {s: load_split(cfg, s) for s in ("train", "validation", "test")}
    article = {s: [clean_article(t) for t in d.article] for s, d in split.items()}
    reference = {s: [clean_reference(t) for t in d.highlights] for s, d in split.items()}
    rows = draw(len(article["test"]), cfg["sample"]["test"], cfg["seed"])
    pilot = draw(len(article["validation"]), cfg["sample"]["pilot"], cfg["seed"])
    tokens = token_counts(tokenizer, article["test"])
    limit, d = cfg["model"]["max_input_tokens"], cfg["duplicates"]
    best, _ = compare(article["test"], article["train"], d["words"], d["common"], processes=4)
    save_texts("news_sample.json.gz", [{"row": i, "id": split["test"].id[i], "article": article["test"][i],
                                        "reference": reference["test"][i], "tokens": tokens[i]} for i in rows])
    save_texts("news_pilot.json.gz", [{"row": i, "id": split["validation"].id[i], "article": article["validation"][i],
                                       "reference": reference["validation"][i]} for i in pilot])
    write_json(OUT / "sample_ids.json", {
        "note": "Rows and IDs of CNN/DailyMail 3.0.0 at the pinned revision. The pilot was only used to write the code.",
        "seed": cfg["seed"], "test_rows": rows, "test_ids": [split["test"].id[i] for i in rows],
        "pilot_rows": pilot, "pilot_ids": [split["validation"].id[i] for i in pilot]})
    in_sample = set(rows)
    report = {"rows": {s: len(x) for s, x in article.items()}}
    train_articles, train_refs = set(article["train"]), set(reference["train"])
    for s in article:
        words = [len(t.split()) for t in article[s]]
        report[s] = {
            "empty_articles": sum(not t for t in article[s]), "empty_references": sum(not t for t in reference[s]),
            "same_article_twice": len(article[s]) - len(set(article[s])), "same_id_twice": int(split[s].id.duplicated().sum()),
            "same_reference_twice": len(reference[s]) - len(set(reference[s])),
            "article_words": describe(words), "reference_words": describe([len(t.split()) for t in reference[s]]),
            "reference_lines": describe([t.count("\n") + 1 for t in reference[s]]),
            "reference_with_READ_or_CLICK_HERE": sum(bool(re.search(r"\bREAD\b|CLICK HERE|Click here", t)) for t in reference[s]),
            "article_starts_with_byline": sum(bool(re.match(r"By \.", t)) for t in article[s]),
            "article_with_CNN_dateline": sum("(CNN)" in t[:80] for t in article[s])}
    report["test_and_train"] = {
        "same_article_all": sum(t in train_articles for t in article["test"]),
        "same_reference_all": sum(t in train_refs for t in reference["test"]),
        "same_article_sample": sum(article["test"][i] in train_articles for i in rows),
        "same_reference_sample": sum(reference["test"][i] in train_refs for i in rows),
        "near_all": shares(best), "near_sample": shares([best[i] for i in rows]), "articles_all": len(best), "articles_sample": len(rows),
        "near_duplicate_ids_sample": {split["test"].id[i]: {"share": round(best[i][0], 3), "train_id": split["train"].id[best[i][1]]}
                                      for i in rows if best[i][0] >= d["near"]}}
    report["tokens"] = {"limit": limit, "all": describe(tokens), "sample": describe([tokens[i] for i in rows]),
                        "truncated_all": sum(t > limit for t in tokens), "truncated_sample": sum(tokens[i] > limit for i in in_sample)}
    return report


def bills(cfg, tokenizer):
    b, d, split = cfg["billsum"], cfg["duplicates"], load_bills(cfg)
    text = {s: [clean_bill(t) for t in x.text] for s, x in split.items()}
    summary = {s: [clean_bill(t) for t in x.summary] for s, x in split.items()}
    title = {s: [clean_bill(t) for t in x.title] for s, x in split.items()}
    test = draw(len(text["test"]), b["test"], cfg["seed"])
    valid = draw(len(text["train"]), b["validation"], cfg["seed"])
    kept_apart = [text["test"][i] for i in test] + [text["train"][i] for i in valid]
    _, holds_test = compare(text["test"], text["train"], d["words"], d["common"], processes=4)
    _, holds_apart = compare(kept_apart, text["train"], d["words"], d["common"], processes=4)
    titles, sample_titles, valid_rows = set(title["test"]), {title["test"][j] for j in test}, set(valid)
    near = {i for i, h in enumerate(holds_apart) if h >= d["near"]} - valid_rows
    same_title = {i for i, t in enumerate(title["train"]) if t in sample_titles} - valid_rows
    train = [i for i in range(len(text["train"])) if i not in valid_rows | near | same_title and text["train"][i] and summary["train"][i]]
    tokens = {s: token_counts(tokenizer, x) for s, x in text.items()}
    target = token_counts(tokenizer, summary["train"])
    write_json(OUT / "billsum_ids.json", {
        "note": "Row numbers of BillSum at the pinned revision. Validation comes from the official training split.",
        "seed": cfg["seed"], "test_rows": test, "validation_rows": valid, "training_rows_used": len(train),
        "training_rows_removed": sorted(near | same_title)})
    save_texts("billsum_sample.json.gz", [{"row": i, "text": text["test"][i], "reference": summary["test"][i],
                                           "tokens": tokens["test"][i]} for i in test])
    limit = b["max_input_tokens"]
    return {"rows": {s: len(x) for s, x in text.items()}, "same_text_in_train_and_test": len(set(text["train"]) & set(text["test"])),
            "train_rows_near_duplicate_of_any_test_bill": sum(h >= d["near"] for h in holds_test),
            "train_rows_with_a_title_of_the_test_split": sum(t in titles for t in title["train"]),
            "removed_from_training": {"near_duplicate_of_a_bill_kept_apart": len(near), "same_title_as_a_test_bill": len(same_title),
                                      "both_reasons_counted_once": len(near | same_title)},
            "training_rows_used": len(train), "text_words": describe([len(t.split()) for t in text["train"]]),
            "summary_words": describe([len(t.split()) for t in summary["train"]]), "summary_tokens_train": describe(target),
            "summaries_over_target_limit_train": sum(t > b["max_target_tokens"] for t in target),
            "truncated_test_sample": sum(tokens["test"][i] > limit for i in test),
            "truncated_train_used": sum(tokens["train"][i] > limit for i in train), "test_sample": len(test)}


def main():
    from transformers import AutoTokenizer
    cfg, start = load_config(), time.time()
    OUT.mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    report = {"news": news(cfg, tokenizer)}
    write_json(OUT / "data.json", report)
    print("news", round(time.time() - start), "s", flush=True)
    report["billsum"] = bills(cfg, tokenizer)
    report["seconds"] = round(time.time() - start, 1)
    write_json(OUT / "data.json", report)
    print(json.dumps(report, indent=1)[:6000])


if __name__ == "__main__":
    main()
