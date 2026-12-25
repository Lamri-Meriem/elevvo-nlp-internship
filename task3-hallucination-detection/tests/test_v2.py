"""Version 2 checks: leakage, labels, metrics, and version 1 left unchanged."""
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.data import ROOT, SPLIT_FILE, evidence_sentences, is_copied, normalise
from src.metrics import bootstrap, choose_threshold, evaluate
from src.v2.compare import Results, clearly_higher, clearly_lower, resampled_counts, review_cost
from src.v2.data import (CONFIG, DEV_FILE, NEW_TEST_FILE, build, load_dev, mix, read_records,
                         short_yes_no)
from src.v2.models import Combined, folds, nli_scores, out_of_fold, sentences

V1_COMMIT = "9a91bd6"  # the last commit of version 1
V1_FILES = ["config.yaml", ":(glob)src/*.py", ":(glob)reports/*.md", "reports/results",
            "reports/figures", "docs/decisions.md", "docs/experiments.md", "docs/limitations.md",
            "docs/labels-to-judge.md"]
# The only version 1 text changed later: a wrong percentage (docs/decisions.md, decision 10).
V1_CORRECTION = {
    "reports/final.md": [("(validation) | 96% |", "(validation) | 94% |")],
    "reports/phase-5.md": [("96% of right answers", "94% of right answers")],
    "docs/decisions.md": [("96% of right answers", "94% of right answers"), ("Phase 4 missed this.\n", """Phase 4 missed this.

**Correction (2026-12-24):** I first wrote 96% here. That came from a quick check that also counted
an answer inside a longer word, such as "no" in "november". The rule only counts whole words:
1,880 of 1,999, or 94%. The rule and its results never used the 96%.
""")],
}


@pytest.fixture(scope="module")
def rows():
    return pd.concat([pd.read_parquet(DEV_FILE), pd.read_parquet(NEW_TEST_FILE)], ignore_index=True)


@pytest.fixture(scope="module")
def records(rows):
    return rows.drop_duplicates("record_id").set_index("record_id")


@pytest.fixture(scope="module")
def v1():
    r = pd.read_parquet(SPLIT_FILE, columns=["record_id", "split", "group_id", "explored"])
    return r.drop_duplicates("record_id").set_index("record_id")


def test_version_1_files_are_unchanged():
    if subprocess.run(["git", "cat-file", "-e", V1_COMMIT], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("needs the git history")
    out = subprocess.run(["git", "diff", "--name-only", "--diff-filter=a", V1_COMMIT, "--", *V1_FILES],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert set(out.split()) <= set(V1_CORRECTION)
    for path, changes in V1_CORRECTION.items():
        text = subprocess.run(["git", "show", f"{V1_COMMIT}:{path}"], cwd=ROOT, capture_output=True,
                              check=True).stdout.decode("utf-8").replace("\r\n", "\n")
        for old, new in changes:
            assert text.count(old) == 1
            text = text.replace(old, new)
        assert (ROOT / path).read_text(encoding="utf-8") == text


def test_right_answers_copied_on_validation(rows):
    right = rows[(rows.split == "validation") & (rows.label == 0)]
    assert (is_copied(right.answer, right.evidence).sum(), len(right)) == (1880, 1999)


def test_old_test_set_is_never_used(records, v1):
    assert set(v1.loc[records.index, "split"]) == {"train", "validation"}


def test_validation_is_the_same_as_in_version_1(records, v1):
    assert set(records.index[records.split == "validation"]) == set(v1.index[v1.split == "validation"])


def test_new_test_comes_from_usable_training_records(records, v1):
    new = records.index[records.split == "new_test"]
    assert set(v1.loc[new, "split"]) == {"train"}
    barred = set(v1.group_id[v1.explored]) | set(v1.group_id[read_records()])
    assert not set(records.group_id[new]) & barred
    assert len(set(read_records())) == 46


@pytest.mark.parametrize("key", ["group_id", "question", "evidence", "sentence"])
def test_nothing_is_shared_between_splits(records, key):
    if key == "sentence":
        values = records.evidence.map(lambda t: list(evidence_sentences(t)))
    else:
        values = records[key].map(normalise) if key != "group_id" else records[key]
    pairs = pd.DataFrame({"split": records.split, "key": values}).explode("key").dropna()
    assert (pairs.groupby("key").split.nunique() == 1).all()


def test_two_answers_per_record_with_both_labels(rows):
    assert (rows.groupby("record_id").label.agg(lambda x: sorted(x) == [0, 1])).all()


def test_labels_and_answers_match_version_1(rows):
    old = pd.read_parquet(SPLIT_FILE, columns=["record_id", "label", "answer"],
                          filters=[("split", "in", ["train", "validation"])])
    both = rows.merge(old, on=["record_id", "label"], suffixes=("", "_old"))
    assert len(both) == len(rows) and (both.answer == both.answer_old).all()


def test_sizes_match_the_plan(records):
    new = records[records.split == "new_test"]
    assert new.hard.sum() == 130 and new.hard_copied.sum() == 15 and new.hard_yes_no.sum() == 115
    assert abs(new.main_part.fillna(False).astype(bool).sum() - 1500) <= 10
    assert (new.main_part.astype(bool) | new.hard).all()
    val = records[records.split == "validation"]
    assert (val.hard.sum(), val.hard_copied.sum(), val.hard_yes_no.sum()) == (132, 19, 113)
    assert records[records.split == "train"].hard.sum() == 323


def test_main_part_has_the_validation_mix(records):
    share = lambda r: pd.Series(mix(r)).value_counts(normalize=True)
    main = records[(records.split == "new_test") & records.main_part.fillna(False).astype(bool)]
    gap = share(main).sub(share(records[records.split == "validation"]), fill_value=0).abs()
    assert gap.max() < 0.005


def test_hard_case_definition(rows):
    copied = pd.Series(is_copied(rows.answer, rows.evidence), rows.index)
    wrong, right = rows[rows.label == 1], rows[rows.label == 0]
    assert (copied[wrong.index] == wrong.hard_copied).all()
    assert (right.answer.map(normalise).isin(["yes", "no"]) == right.hard_yes_no).all()


def test_split_is_repeatable(rows):
    again = build()
    assert again[again.split != "unused"].set_index(["record_id", "label"]).split.sort_index().equals(
        rows.set_index(["record_id", "label"]).split.sort_index())


def test_new_test_cannot_be_loaded_early():
    with pytest.raises(ValueError):
        load_dev("new_test")


def test_validation_code_never_names_the_new_test_file():
    for name in ("validate", "models", "compare"):
        assert "NEW_TEST_FILE" not in (ROOT / "src" / "v2" / f"{name}.py").read_text(encoding="utf-8")


def test_folds_keep_linked_records_together():
    train = load_dev("train")
    held_once = np.zeros(len(train))
    for fit, held in folds(train):
        assert not set(train.group_id.iloc[fit]) & set(train.group_id.iloc[held])
        held_once[held] += 1
    assert (held_once == 1).all()


def test_out_of_fold_model_never_saw_the_group():
    class Memory:
        def fit(self, rows):
            self.seen = set(rows.group_id)
            return self

        def score(self, rows, column):
            return rows.group_id.isin(self.seen).to_numpy(float)

    assert (out_of_fold(load_dev("train"), Memory) == 0).all()


def test_template_is_the_same_for_both_classes():
    rows = pd.DataFrame({"question": ["Who wrote the book? "] * 2, "answer": ["Anna Reed", "Mark Hill."],
                         "answer_no_stop": ["Anna Reed", "Mark Hill"], "evidence": ["x", "x"]})
    assert sentences(rows, "template") == [
        'The answer to the question "Who wrote the book?" is "Anna Reed".',
        'The answer to the question "Who wrote the book?" is "Mark Hill".']
    assert sentences(rows, "question_answer")[1] == "Who wrote the book?  Mark Hill.".replace("  ", " ")


def test_nli_scores_line_up_and_are_reused(tmp_path):
    class Fake:
        def predict(self, premises, texts):
            return {"entailment": np.array([len(t) / 1000 for t in texts])}

    rows = load_dev("validation").iloc[:1500]
    first = nli_scores(lambda: Fake(), rows, "template", tmp_path)
    assert np.allclose(first, [1 - len(t) / 1000 for t in sentences(rows, "template")])
    assert np.array_equal(first, nli_scores(None, rows, "template", tmp_path))  # no model needed


def test_combined_model_uses_nli_only_when_asked():
    rows = load_dev("train").iloc[:400].reset_index(drop=True)
    tfidf, nli = np.where(rows.label == 1, 0.7, 0.3), rows.label.to_numpy(float)
    without, with_nli = (Combined(u).fit(rows, tfidf, nli) for u in (False, True))
    assert np.array_equal(without.score(rows, tfidf, nli), without.score(rows, tfidf, 1 - nli))
    assert not np.allclose(with_nli.score(rows, tfidf, nli), with_nli.score(rows, tfidf, 1 - nli))


def test_review_cost_and_its_redraws():
    assert review_cost(830, 12, 10) == 950 and review_cost(119, 19, 10) == 309
    rng = np.random.default_rng(0)
    y, s, g = np.tile([0, 1], 100), rng.random(200), np.repeat(np.arange(100), 2)
    fp, fn = resampled_counts(y, s, 0.5, g, 200, 42)
    recall = bootstrap(y, s, 0.5, g, 200, 42)["recall"]
    assert np.allclose(1 - fn / 100, recall)  # same re-draws as version 1's intervals
    assert abs(fp.mean() - evaluate(y, s, 0.5)["fp"]) < 2


def test_90_percent_rule():
    y = np.array([1] * 9 + [0] + [1] + [0] * 5)
    s = np.linspace(1, 0, len(y))
    t = choose_threshold(y, s, 0.90)
    assert evaluate(y, s, t)["precision"] >= 0.90 and evaluate(y, s, t)["recall"] == 1.0


def test_difference_is_paired():
    rows = load_dev("validation").iloc[:200].reset_index(drop=True)
    r = Results(rows, {"all": None})
    s = np.random.default_rng(1).random(len(rows))
    r.add("a", s, 0.5)
    r.add("b", s, 0.5)
    assert r.difference("a", "b", "all", "cost10") == {"difference": 0.0, "ci": [0.0, 0.0]}


def test_model_without_a_threshold_never_wins():
    rows = load_dev("validation").iloc[:200].reset_index(drop=True)
    r = Results(rows, {"all": None})
    r.add("a", np.zeros(len(rows)), None)
    r.add("b", np.ones(len(rows)), 0.5)
    d = r.difference("a", "b", "all", "cost10")
    assert d is None and not clearly_lower(d) and not clearly_higher(d)
    assert r.difference("a", "b", "all", "auroc")["difference"] == 0


def test_short_yes_no_has_one_word_per_answer():
    short = short_yes_no(load_dev("validation"))
    assert short.record_id.nunique() == 49 and len(short) == 98
    assert short.answer.isin(["yes", "no"]).all()
    assert (short.groupby("record_id").answer.nunique() == 2).all()
