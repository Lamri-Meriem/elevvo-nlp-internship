"""Checks on the saved split. Overlaps are recomputed from the text itself, so
these tests do not trust the group ids made by src/data.py."""
import pandas as pd
import pytest

from src.data import (SPLIT_FILE, build, evidence_sentences, load_config, load_raw,
                      normalise, strip_final_stop)

READ_RECORDS = {6252, 4684, 1731, 4742, 4521, 5011}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def raw(cfg):
    return load_raw(cfg)


@pytest.fixture(scope="module")
def rows():
    assert SPLIT_FILE.exists(), "run: python -m src.data"
    return pd.read_parquet(SPLIT_FILE)


@pytest.fixture(scope="module")
def records(rows):
    return rows.drop_duplicates("record_id").set_index("record_id")


def keys_in_two_splits(split, keys):
    pairs = pd.DataFrame({"split": split, "key": keys}).explode("key").dropna()
    return (pairs.groupby("key").split.nunique() > 1).sum()


def test_overlap_check_can_fail():
    assert keys_in_two_splits(["train", "test"], [["a", "b"], ["b"]]) == 1


def test_split_names(rows):
    assert set(rows.split) == {"train", "validation", "test"}


def test_no_record_in_two_splits(rows):
    assert (rows.groupby("record_id").split.nunique() == 1).all()


def test_no_question_in_two_splits(records):
    assert keys_in_two_splits(records.split, records.question.map(normalise)) == 0


def test_no_evidence_in_two_splits(records):
    assert keys_in_two_splits(records.split, records.evidence.map(normalise)) == 0


def test_no_evidence_sentence_in_two_splits(records):
    sentences = records.evidence.map(lambda t: list(evidence_sentences(t)))
    assert keys_in_two_splits(records.split, sentences) == 0


def test_every_record_kept_once_per_label(rows, raw):
    assert len(rows) == 2 * len(raw)
    assert set(rows.record_id) == set(range(len(raw)))
    assert not rows.duplicated(["record_id", "label"]).any()
    assert set(rows.label) == {0, 1}


def test_labels_and_text_match_the_source(rows, raw):
    source = raw.loc[rows.record_id].reset_index(drop=True)
    expected = source.right_answer.where(rows.label == 0, source.hallucinated_answer)
    assert (rows.answer == expected).all()
    assert (rows.question == source.question).all()
    assert (rows.evidence == source.knowledge).all()


def test_read_and_explored_records_not_in_test(records):
    assert "test" not in set(records.loc[list(READ_RECORDS), "split"])
    assert not records.loc[records.split == "test", "explored"].any()


@pytest.mark.parametrize("column,max_gap", [("similar_length", 1), ("same_length", 0)])
def test_length_subsets(records, raw, column, max_gap):
    gap = [abs(len(h.split()) - len(r.split()))
           for h, r in zip(raw.hallucinated_answer, raw.right_answer)]
    assert (records[column] == [g <= max_gap for g in gap]).all()


@pytest.mark.parametrize("column", ["similar_length", "same_length"])
def test_subset_is_shared_fairly(records, column):
    for name in ("validation", "test"):
        share = (records.split[records[column]] == name).mean()
        assert share == pytest.approx(0.20, abs=0.01)


@pytest.mark.parametrize("column", ["shared_evidence", "damaged"])
def test_validation_looks_like_test(records, column):
    rate = records.groupby("split")[column].mean()
    assert rate["validation"] == pytest.approx(rate["test"], abs=0.005)


def test_read_records_are_in_train(records):
    assert set(records.loc[list(READ_RECORDS), "split"]) == {"train"}


@pytest.mark.parametrize("before,after", [
    ("Metallica.", "Metallica"), ("Metallica", "Metallica"),
    ("St. Louis", "St. Louis"), ("Who?", "Who?")])
def test_strip_final_stop(before, after):
    assert strip_final_stop(before) == after


def test_final_stop_removed_from_both_classes(rows):
    assert (rows.answer_no_stop == rows.answer.map(strip_final_stop)).all()
    changed = rows.answer_no_stop != rows.answer
    assert set(rows.label[changed]) == {0, 1}


def test_split_is_repeatable(rows, cfg):
    pd.testing.assert_frame_equal(build(cfg), rows, check_dtype=False)
