"""Span recovery, split leakage and labels."""
import numpy as np
import pytest

from src.data import RAW, SPLITS, load_relations, load_split, normalize, paper_id, read_raw, span_text

pytestmark = pytest.mark.skipif(not (RAW / "test.parquet").exists(), reason="run python -m src.data first")


@pytest.fixture(scope="module")
def splits():
    return {s: load_split(s) for s in SPLITS}


def test_span_end_is_inclusive_on_real_examples(splits):
    # With an exclusive end, the first one would read "Text" and one-word mentions would be empty.
    first = read_raw("validation").iloc[0]
    start, end, _ = first.flatten_mentions[0]
    assert span_text(first.flatten_tokens, start, end) == "text summarization"
    for s in ("train", "validation"):
        assert (splits[s].end == splits[s].start).any()
        assert (splits[s].text.str.len() > 0).all()


def test_flat_spans_agree_with_paragraph_spans_except_one_topic(splits):
    # The flat offsets of test topic 1034 are wrong in the source file and are corrected.
    assert not splits["train"].offset_fixed.any() and not splits["validation"].offset_fixed.any()
    fixed = splits["test"][splits["test"].offset_fixed]
    assert set(fixed.topic) == {1034} and len(fixed) == 63
    assert fixed.text.iloc[0] == "text classification task"


def test_mention_is_inside_its_sentence(splits):
    for m in splits.values():
        assert np.mean([t in s for t, s in zip(m.text, m.sentence)]) > 0.999


def test_no_topic_is_shared_between_splits(splits):
    ids = [set(m.topic) for m in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert [len(i) for i in ids] == [221, 100, 200]


def test_every_relation_points_to_known_clusters(splits):
    for s in ("train", "validation"):
        known = splits[s].groupby("topic").cluster.agg(set)
        for topic, links in load_relations(s).items():
            assert all(p in known[topic] and c in known[topic] and p != c for p, c in links)


def test_test_answers_are_hidden_before_the_final_run(splits):
    assert not {"cluster", "hard_10", "hard_20"} & set(splits["test"].columns)
    with pytest.raises(SystemExit):
        load_relations("test")


def test_normalize():
    assert normalize("Sub - Pixel  CNN's") == "sub pixel cnn s"


def test_every_mention_has_a_paper(splits):
    # An empty id would make different papers look like one paper in the search task.
    for m in splits.values():
        assert (m.paper.str.len() > 0).all()
        assert m.paper.str.startswith("unknown").mean() < 0.001


def test_one_paper_id_means_one_title_inside_a_topic():
    for s in SPLITS:
        for t in read_raw(s).itertuples():
            ids = [paper_id(t.metadata, d) or f"unknown-{d}" for d in range(len(t.metadata["title"]))]
            assert len(set(zip(ids, t.metadata["title"]))) == len(set(ids))
