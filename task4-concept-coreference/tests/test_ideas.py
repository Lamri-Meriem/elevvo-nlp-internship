"""The filler rule and the training loss, on hand-made examples."""
import pandas as pd
import pytest
import torch

from src.abbrev import expand, find_pairs
from src.clean import clean, filler_words
from src.finetune import pair_loss


def test_clean_keeps_something():
    assert clean("matrix factorization scheme", {"scheme"}) == "matrix factorization"
    assert clean("problem", {"problem"}) == "problem"
    assert clean("non - parametric model", {"model"}) == "non-parametric"


def test_filler_needs_enough_pairs_topics_and_agreement():
    rows = [{"topic": t, "norm": n, "cluster": c} for t in range(3)
            for n, c in [("sorting", 0), ("sorting problem", 0), ("deep sorting", 1)]]
    train = pd.DataFrame(rows)
    assert filler_words(train, min_pairs=3) == ["problem"]        # "deep" changes the concept
    assert filler_words(train, min_pairs=4) == []
    assert filler_words(train, min_pairs=3, min_topics=4) == []


def test_pair_loss_prefers_the_right_groups():
    v = torch.tensor([[1., 0.], [1., 0.1], [0., 1.]])
    good, bad = pair_loss(v, torch.tensor([0, 0, 1])), pair_loss(v, torch.tensor([0, 1, 0]))
    assert good < 0.01 < bad
    # by hand: one pair, cosine 1, same concept: log(1 + exp(-20 * 0.5))
    assert pair_loss(v[[0, 0]], torch.tensor([0, 0])).item() == pytest.approx(4.54e-5, rel=0.01)


def test_abbreviations_are_found_and_expanded():
    text = "We study Natural Language Inference ( NLI ) and long short-term memory ( LSTM ) with a tool ( ABC )".split()
    known = dict(find_pairs(text))
    assert known == {"NLI": "Natural Language Inference", "LSTM": "long short term memory"}
    assert expand("NLI methods", known) == "Natural Language Inference methods"
    assert expand("LSTMs", known) == "long short term memory"
    assert expand("Natural Language Inference ( NLI )", known) == "Natural Language Inference"
    assert expand("sorting ( fast )", known) == "sorting ( fast )"      # nothing to expand, nothing changes
