"""Build the version 2 split from version 1's training and validation records.

    python -m src.v2.data

The used version 1 test rows are filtered out while reading. The new test records are
saved in their own file, which the validation code cannot open.
"""
import numpy as np
import pandas as pd
import yaml

from src.data import ROOT, SPLIT_FILE, fill, is_copied, load_config, normalise

CONFIG = yaml.safe_load((ROOT / "src" / "v2" / "config.yaml").read_text(encoding="utf-8"))
FOLDER = ROOT / "data" / "v2"
DEV_FILE = FOLDER / "dev.parquet"            # training and validation
NEW_TEST_FILE = FOLDER / "new_test.parquet"  # used once, at the end


def add_hard_cases(rows):
    """A record is hard if its hallucinated answer is copied from the evidence, or its
    right answer is exactly yes or no (docs/v2-plan.md, section 4)."""
    rows = rows.copy()
    copied = is_copied(rows.answer, rows.evidence) & (rows.label == 1).to_numpy()
    yes_no = rows.answer.map(normalise).isin(["yes", "no"]) & (rows.label == 0)
    rows["hard_copied"] = pd.Series(copied, rows.index).groupby(rows.record_id).transform("any")
    rows["hard_yes_no"] = yes_no.groupby(rows.record_id).transform("any")
    rows["hard"] = rows.hard_copied | rows.hard_yes_no
    return rows


def mix(records):
    """The mix that the main part of the new test copies from validation."""
    length = np.select([records.same_length, records.similar_length], ["same", "within"], "other")
    return np.array([f"{a}|{b}|{c}" for a, b, c in
                     zip(length, records.shared_evidence, records.damaged)])


def read_records():
    return load_config()["data"]["read_records"] + CONFIG["read_two_sentence_check"]


def assign(records):
    """Return the split of each record and whether it is in the main part of the new test."""
    train = (records.split == "train").to_numpy()
    groups = records.group_id.to_numpy()
    barred = set(groups[records.explored]) | set(groups[records.record_id.isin(read_records())])
    usable = train & ~np.isin(groups, list(barred))

    size = CONFIG["new_test_main_records"]
    counts = pd.Series(mix(records[~train])).value_counts()
    room = (counts * size / counts.sum()).round().astype(int)
    part = np.where(train, "train", "validation").astype(object)
    fill(part, "main", groups, mix(records), room, ~usable, CONFIG["seed"])

    split = np.where(part == "main", "new_test", part).astype(object)
    hard_groups = groups[usable & records.hard.to_numpy()]
    extra = np.isin(groups, hard_groups) & (split == "train")
    split[extra] = np.where(records.hard[extra], "new_test", "unused")  # linked records leave training too
    return split, part == "main"


def build():
    rows = pd.read_parquet(SPLIT_FILE, filters=[("split", "in", ["train", "validation"])])
    rows = add_hard_cases(rows.reset_index(drop=True))
    records = rows.drop_duplicates("record_id")
    split, main_part = assign(records)
    rows["split"] = rows.record_id.map(dict(zip(records.record_id, split)))
    rows["main_part"] = rows.record_id.map(dict(zip(records.record_id, main_part)))
    return rows


def load_dev(name):
    """Training or validation rows. The new test set cannot be loaded from here."""
    if name not in ("train", "validation"):
        raise ValueError("only train and validation may be loaded before the final test")
    rows = pd.read_parquet(DEV_FILE)
    return rows[rows.split == name].reset_index(drop=True)


def short_yes_no(rows):
    """Yes/no records whose hallucinated answer starts with the opposite word, cut to it."""
    first = rows.answer.map(normalise).str.split().str[0].fillna("")
    short = rows.assign(answer=first)[rows.hard_yes_no]
    right = short[short.label == 0].set_index("record_id").answer
    opposite = right.map({"yes": "no", "no": "yes"})
    wrong = short[short.label == 1].set_index("record_id").answer
    keep = wrong.index[wrong == opposite.loc[wrong.index]]
    short = short[short.record_id.isin(keep)].reset_index(drop=True)
    short["answer_no_stop"] = short.answer
    return short


def main():
    rows = build()
    FOLDER.mkdir(parents=True, exist_ok=True)
    rows[rows.split.isin(["train", "validation"])].drop(columns="main_part").to_parquet(DEV_FILE, index=False)
    rows[rows.split == "new_test"].to_parquet(NEW_TEST_FILE, index=False)
    records = rows.drop_duplicates("record_id")
    print("records:", records.split.value_counts().to_dict(), "| main part:", int(records.main_part.sum()),
          "| hard part:", int((records.hard & (records.split == "new_test")).sum()))
    dev = records[records.split.isin(["train", "validation"])]
    print(dev.groupby("split")[["hard", "hard_copied", "hard_yes_no"]].sum())


if __name__ == "__main__":
    main()
