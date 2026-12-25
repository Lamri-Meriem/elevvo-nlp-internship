"""Download HaluEval QA, build the grouped, stratified split and save it.

Run from the project root:  python -m src.data
"""
import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "data" / "processed" / "answers.parquet"
MIN_SENTENCE_WORDS = 6  # shorter evidence sentences are too generic to link records


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def load_raw(cfg):
    """Return the raw records, downloading the pinned file if it is missing."""
    c = cfg["data"]
    path = ROOT / "data" / "raw" / c["file"]
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(c["dataset"], c["file"], repo_type="dataset",
                        revision=c["revision"], local_dir=ROOT / "data" / "raw")
    if hashlib.sha256(path.read_bytes()).hexdigest() != c["sha256"]:
        raise ValueError(f"{path} is not the expected version of the dataset")
    return pd.read_parquet(path)


def normalise(text):
    """Lower-case and drop punctuation, so near-identical texts compare equal."""
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\W+", " ", text).strip()


def is_copied(answers, evidence):
    """True where the answer is found word for word in the evidence."""
    return np.array([f" {normalise(a)} " in f" {normalise(e)} "
                     for a, e in zip(answers, evidence)], dtype=bool)


def evidence_sentences(text):
    parts = re.split(r'(?<=[.!?])\s*(?=[A-Z"])', text)
    return {s for s in map(normalise, parts) if len(s.split()) >= MIN_SENTENCE_WORDS}


def word_count(answers):
    return answers.str.split().str.len()


def strip_final_stop(answer):
    """Remove one final full stop. Applied to both classes alike."""
    return answer.rstrip().removesuffix(".").rstrip()


def link_groups(key_lists):
    """Give records that share any key, directly or through others, one group id."""
    parent = list(range(len(key_lists)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen = {}
    for i, keys in enumerate(key_lists):
        for key in keys:
            a, b = find(first_seen.setdefault(key, i)), find(i)
            parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(key_lists))])


def explored_records(basic_groups, read_records):
    """Records already compared with their labels in Phase 4, barred from test.

    Repeats the random half used to compare the similar-length options, plus the
    records we read by hand. The seed is fixed because that half was already used.
    """
    groups = np.unique(basic_groups)
    order = np.random.default_rng(42).permutation(groups)
    half = set(order[:len(groups) // 2]) | set(basic_groups[read_records])
    return np.isin(basic_groups, list(half))


def fill(split, name, groups, strata, room, blocked, seed):
    """Move whole training groups into `name` until each stratum's room is used.

    Changes `split` in place and returns the places that could not be filled.
    """
    room = dict(room)
    members = pd.Series(np.arange(len(groups))).groupby(groups).apply(np.array)
    for g in np.random.default_rng(seed).permutation(np.unique(groups)):
        rows = members[g]
        if split[rows[0]] != "train" or blocked[rows].any():
            continue
        values, counts = np.unique(strata[rows], return_counts=True)
        if all(room.get(v, 0) >= n for v, n in zip(values, counts)):
            split[rows] = name
            for v, n in zip(values, counts):
                room[v] -= n
    return {k: n for k, n in room.items() if n}


def assign_splits(groups, strata, linked, damaged, barred, read, fractions, seed):
    """Build test first, then a validation set that looks like it.

    Validation copies test's counts for each mix of length group, shared evidence
    and damaged text (docs/decisions.md, decision 7). Places that cannot be filled
    go to records with neither shared evidence nor damaged text.
    """
    split = np.full(len(groups), "train", dtype=object)
    size = {s: (strata == s).sum() for s in np.unique(strata)}
    left = fill(split, "test", groups, strata,
                {s: round(n * fractions["test"]) for s, n in size.items()}, barred, seed)
    if left:
        raise ValueError(f"test could not be filled, still missing: {left}")

    mix = np.array([f"{s}|{l}|{d}" for s, l, d in zip(strata, linked, damaged)])
    fill(split, "validation", groups, mix,
         pd.Series(mix[split == "test"]).value_counts(), read, seed)
    room = {s: round(n * fractions["validation"]) - (strata[split == "validation"] == s).sum()
            for s, n in size.items()}
    left = fill(split, "validation", groups, strata, room, read | linked | damaged, seed)
    if left:
        raise ValueError(f"validation could not be filled, still missing: {left}")
    return split


def build(cfg):
    """Return one row per answer (two per record), with labels and splits."""
    c = cfg["data"]
    raw = load_raw(cfg)
    questions = raw.question.map(normalise)
    evidence = raw.knowledge.map(normalise)
    basic_keys = [[("q", q), ("e", e)] for q, e in zip(questions, evidence)]
    all_keys = [k + [("s", s) for s in evidence_sentences(text)]
                for k, text in zip(basic_keys, raw.knowledge)]
    groups = link_groups(all_keys)
    barred = explored_records(link_groups(basic_keys), c["read_records"])

    gap = (word_count(raw.hallucinated_answer) - word_count(raw.right_answer)).abs()
    subset = c["similar_length"]
    strata = np.select([gap <= subset["secondary_max_word_gap"],
                        gap <= subset["max_word_gap"]], ["same", "within"], "other")
    linked = pd.Series(groups).duplicated(keep=False).to_numpy()
    damaged = raw.knowledge.str.contains('""', regex=False).to_numpy()
    read = np.isin(groups, groups[c["read_records"]])
    split = assign_splits(groups, strata, linked, damaged, barred, read,
                          c["split_fractions"], cfg["seed"])

    records = pd.DataFrame({
        "record_id": np.arange(len(raw)),
        "group_id": groups,
        "split": split,
        "explored": barred,
        "shared_evidence": linked,
        "damaged": damaged,
        "similar_length": gap <= subset["max_word_gap"],
        "same_length": gap <= subset["secondary_max_word_gap"],
        "question": raw.question,
        "evidence": raw.knowledge,
    })
    parts = [records.assign(answer=raw[column], label=label)
             for column, label in c["labels"].items()]
    rows = pd.concat(parts).sort_values(["record_id", "label"], ignore_index=True)
    rows["answer_no_stop"] = rows.answer.map(strip_final_stop)
    return rows


def main():
    rows = build(load_config())
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(SPLIT_FILE, index=False)
    records = rows.drop_duplicates("record_id")
    print(records.groupby("split").agg(
        records=("record_id", "size"), groups=("group_id", "nunique"),
        similar_length=("similar_length", "sum"), same_length=("same_length", "sum"),
        explored=("explored", "sum")))


if __name__ == "__main__":
    main()
