import pytest

from src.sentences import split_sentences


@pytest.mark.parametrize("text,expected", [
    ("He sang. She danced.", ["He sang.", "She danced."]),
    ("It is a base.RAAF Base is big.", ["It is a base.", "RAAF Base is big."]),
    ("William H. Macy acted. He won.", ["William H. Macy acted.", "He won."]),
    ("No. 11 Squadron flew to St. Louis.", ["No. 11 Squadron flew to St. Louis."]),
    ("It rose 3.5 points.", ["It rose 3.5 points."]),
    ("no full stop", ["no full stop"])])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected
