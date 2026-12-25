import numpy as np
import pytest
import sacrebleu

from src.metrics import Scorer, draws, interval, same_typography, wilson

REF = ["Le chat est assis sur le tapis rouge.", "Il ne veut pas venir demain matin.", "Les blogueurs parlent de la loi."]
OUT = ["Le chat est sur le tapis rouge.", "Il ne veut pas venir demain.", "Les blogueurs discutent de la nouvelle loi."]


def test_same_as_sacrebleu():
    score = Scorer(OUT, REF).score()
    assert score["bleu"] == pytest.approx(sacrebleu.corpus_bleu(OUT, [REF]).score)
    assert score["chrf"] == pytest.approx(sacrebleu.corpus_chrf(OUT, [REF]).score)


def test_resample_same_as_scoring_the_resampled_texts():
    rows = np.array([2, 0, 2])
    score = Scorer(OUT, REF).score(rows)
    o, r = [OUT[i] for i in rows], [REF[i] for i in rows]
    assert score["bleu"] == pytest.approx(sacrebleu.corpus_bleu(o, [r]).score)
    assert score["chrf"] == pytest.approx(sacrebleu.corpus_chrf(o, [r]).score)


def test_perfect_and_empty():
    perfect = Scorer(REF, REF).score()
    assert perfect["bleu"] == pytest.approx(100) and perfect["chrf"] == pytest.approx(100)
    assert Scorer(["x"] * 3, REF).score()["bleu"] < 1
    with pytest.raises(ValueError):
        Scorer(OUT[:2], REF)


def test_signature_has_the_settings():
    s = Scorer(OUT, REF).signatures
    assert "tok:13a" in s["bleu"] and "case:mixed" in s["bleu"] and "nc:6" in s["chrf"] and "nw:0" in s["chrf"]
    assert Scorer(OUT, REF).metrics["chrf"].beta == 2      # not in the short signature


def test_draws_are_fixed():
    assert (draws(10, 5, 42) == draws(10, 5, 42)).all()
    assert interval(np.arange(1001)) == [25.0, 975.0]


def test_typography_keeps_the_words():
    assert same_typography("L’« ami » est là…") == same_typography("L'\"ami\" est là...")
    assert same_typography("chat noir") == "chat noir"


def test_wilson():
    low, high = wilson(0, 100)
    assert low == 0 and 0.03 < high < 0.04


def test_parts_rebuild_the_scores():
    from src.evaluate import parts
    outputs = [r.replace("la", "une").replace("pas", "plus") for r in REF * 3]
    s = Scorer(outputs, REF * 3)
    p, score = parts(s), s.score()
    bleu = np.exp(np.mean(np.log(p["ngram_precision"]))) * p["brevity_penalty"]
    pr, rc = p["chrf_precision"], p["chrf_recall"]
    assert bleu == pytest.approx(score["bleu"], abs=0.1)
    assert 5 * pr * rc / (4 * pr + rc) == pytest.approx(score["chrf"], abs=0.1)
