from src.data import clean_article, clean_reference, draw
from src.duplicates import compare
from src.extractive import fit_whole_text, lead, oracle, random_pick, textrank, textrank_scores
from src.text import sentences, words

STORY = ["The storm hit the coast on Sunday.", "Officials said the storm damaged homes on the coast.", "A cat slept.",
         "The coast storm left officials with damaged roads."]


def test_cleaning_changes_only_spaces():
    assert clean_article(" A\u00a0b \n c ") == "A b c"
    assert clean_reference("One .\n\n Two\u00a0. ") == "One .\nTwo ."


def test_words():
    assert words("The team's 3,000 fans don't pay £2.5m") == ["the", "team", "3000", "fans", "don't", "pay", "2.5", "m"]


def test_a_lone_full_stop_is_not_a_sentence():
    assert sentences("He left on Monday. She stayed.") == ["He left on Monday.", "She stayed."]
    assert all(any(c.isalnum() for c in s) for s in sentences("He left on Monday . . She stayed ."))


def test_sample_is_fixed_and_without_repeats():
    a = draw(1000, 50, 42)
    assert a == draw(1000, 50, 42) == sorted(set(a)) and len(a) == 50 and a != draw(1000, 50, 43)


def test_lead_and_random():
    assert lead(STORY) == [0, 1, 2] and lead(STORY[:2]) == [0, 1]
    assert random_pick(STORY, "id1", 42) == random_pick(STORY, "id1", 42)
    assert len({tuple(random_pick(STORY, f"id{i}", 42)) for i in range(20)}) > 1


def test_textrank_prefers_central_sentences():
    score = textrank_scores(STORY)
    assert score.argmin() == 2 and abs(score[2] - 0.15) < 1e-6      # no shared word: only the constant part is left
    assert 2 not in textrank(STORY, 3) and textrank(STORY, 3) == sorted(textrank(STORY, 3))
    assert textrank([], 3) == []


def test_textrank_formula():
    """Two sentences of 3 words with 2 in common: weight 2 / (log 3 + log 3), so both get the same score."""
    a, b = textrank_scores(["storm coast roads", "storm coast homes"])
    assert abs(a - b) < 1e-6 and abs(a - 1) < 1e-4


def test_whole_text_fits():
    keep = fit_whole_text(STORY, [10, 10, 10, 10], 25)
    assert len(keep) == 2 and 2 not in keep and keep == sorted(keep)


def test_oracle_finds_the_sentence():
    assert oracle(STORY, "a cat slept") == [2]
    assert oracle(STORY, "nothing matches here at all") == []


def test_near_duplicates():
    a = "one two three four five six seven eight nine ten"
    best, holds = compare([a, "x " + "y z " * 9], ["something else entirely " * 4, "zero " + a + " eleven"], 8, 20)
    assert best[0] == (1.0, 1) and best[1] == (0.0, -1) and holds == [0.0, 1.0]
