import numpy as np
import pytest

from src.rouge import Rouge, draws, mean_and_interval, wilson


def test_known_values():
    found = Rouge().score(["the cat sat"], ["the cat ran"])
    assert np.allclose(found["f1"][0], [2 / 3, 1 / 2, 2 / 3])


def test_identical_and_unrelated():
    f = Rouge().score(["Cats sleep. Dogs run.", "alpha beta"], ["Cats sleep .\nDogs run .", "gamma delta"])["f1"]
    assert np.allclose(f, [[1, 1, 1], [0, 0, 0]])


def test_rouge_lsum_does_not_depend_on_the_order_of_sentences():
    f = Rouge().score(["Dogs run fast. Cats sleep well."], ["Cats sleep well .\nDogs run fast ."])["f1"][0]
    assert f[2] == 1 and f[1] < 1


def test_lengths_must_match():
    with pytest.raises(ValueError):
        Rouge().score(["a"], [])


def test_intervals():
    values = np.arange(100.0)
    result = mean_and_interval(values, draws(100, 500, 1))
    assert result["score"] == 49.5 and result["interval"][0] < 49.5 < result["interval"][1]
    assert mean_and_interval(np.zeros(100), draws(100, 50, 1)) == {"score": 0.0, "interval": [0.0, 0.0]}
    assert wilson(0, 10)[0] == 0 and wilson(5, 10)[0] < 0.5 < wilson(5, 10)[1]
