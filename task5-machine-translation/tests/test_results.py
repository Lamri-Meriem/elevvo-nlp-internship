"""The saved results must agree with each other. These tests score nothing new."""
import pytest

from src.data import RESULTS, read_json
from src.metrics import Scorer
from src.reading import parse_notes


def saved(name):
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} is not there yet")
    return read_json(path)


def test_notes_format():
    notes = parse_notes("1A | meaning:major:wrong sense:x : y ; name:minor:accent:z | bad reference\n1B | |\n2AB||")
    assert notes[1, "A"][0][0]["words"] == "x : y" and notes[1, "A"][1] == "bad reference"
    assert notes[1, "B"] == ([], "") and set(notes) == {(1, "A"), (1, "B"), (2, "A"), (2, "B")}
    with pytest.raises(ValueError):
        parse_notes("1A | sense:major:p:w |")
    with pytest.raises(ValueError):
        parse_notes("1A ||\n1AB ||")


def test_translations_match_the_sample():
    data, ids = saved("translations.json"), read_json(RESULTS / "sample_ids.json")
    assert [r["id"] for r in data["rows"]] == ids["evaluation"]
    assert all(r["aligned"] == (r["alignment"] > data["alignment_cutoff"]) for r in data["rows"])
    assert "CC BY 3.0" in data["credit"]


def test_metrics_match_the_translations():
    data, metrics = saved("translations.json"), saved("metrics.json")
    rows = [r for r in data["rows"] if r["aligned"]]
    view = metrics["views"]["aligned"]
    assert view["sentences"] == len(rows)
    for m in ("main", "second"):
        score = Scorer([r[m] for r in rows], [r["fr"] for r in rows]).score()
        assert {k: round(v, 2) for k, v in score.items()} == {k: view[m][k]["score"] for k in score}
    assert "tok:13a" in view["signatures"]["bleu"]


def test_controls():
    view = saved("metrics.json")["views"]["aligned"]
    assert view["wrong_reference"]["bleu"]["score"] < 3 < view["copy_source"]["bleu"]["score"] < view["main"]["bleu"]["score"]


def test_reading_counts():
    data = saved("reading.json")
    assert len(data["rows"]) == data["texts"] == 100
    for m in ("main", "second"):
        assert sum(bool(t[m]["errors"]) for t in data["rows"]) == data["summary"][m]["texts_with_an_error"]


def test_headline_with_one_typography():
    """The +2.4 BLEU of the second model, computed again with sacrebleu itself."""
    from sacrebleu.metrics import BLEU
    from src.metrics import same_typography
    rows = [r for r in saved("translations.json")["rows"] if r["aligned"]]
    view = saved("metrics.json")["views"]["same_typography"]
    refs = [[same_typography(r["fr"]) for r in rows]]
    score = {m: BLEU().corpus_score([same_typography(r[m]) for r in rows], refs).score for m in ("main", "second")}
    assert all(abs(score[m] - view[m]["bleu"]["score"]) < 0.02 for m in score)


def test_flags_and_checks_agree():
    checks, flags = saved("checks.json")["checks"], saved("flags_read.json")["checks"]
    for name, by_model in flags.items():
        for m, v in by_model.items():
            assert v["read"] == min(20, checks[name][m]["flagged"]) and v["real"] == len(v["real_errors"]) <= v["read"]


def test_checks_match_the_translations():
    from src.checks import applies, check
    rows = [r for r in saved("translations.json")["rows"] if r["aligned"]]
    checks, ok = saved("checks.json")["checks"], [applies(r["en"], r["fr"]) for r in rows]
    for m in ("main", "second"):
        found = [check(r["en"], r[m], r["fr"]) for r in rows]
        for name in ("negation_lost", "name_changed", "characters_dropped", "sentence_missing"):
            assert sum(bool(f.get(name)) and a.get(name, True) for f, a in zip(found, ok)) == checks[name][m]["flagged"]


def test_explanation_matches_the_translations():
    from src.explain import broken_starts, language_tags, quotes_dropped
    rows, out = [r for r in saved("translations.json")["rows"] if r["aligned"]], saved("explain.json")
    assert out["language_tags"] == language_tags(rows) and out["quotes_dropped"] == quotes_dropped(rows)
    assert out["broken_starts"] == broken_starts(rows)


def test_full_count_of_lost_signs():
    from src.explain import lost_signs
    rows, checks = [r for r in saved("translations.json")["rows"] if r["aligned"]], saved("checks.json")["checks"]
    full = lost_signs(rows)
    assert full == saved("explain.json")["lost_signs"]
    assert full["lost"]["second"] == checks["characters_dropped"]["second"]["flagged"] + full["missed_by_the_check"]["sentences"]


def test_totals_without_language_tags():
    data = saved("reading.json")
    new, old = data["without_missing_language_tags"], data["differences"]
    assert new["any error"]["main"] == data["summary"]["main"]["texts_with_an_error"]
    assert new["serious error"]["p_value"] == old["serious error"]["p_value"] and new["name"]["p_value"] == old["name"]["p_value"]


def test_why_the_two_counts_of_lost_characters_differ():
    """Full count = found by the check + the 18 sentences it missed + a loss that is not a damaged name (human text only)."""
    checks, full = saved("checks.json")["checks"]["characters_dropped"], saved("explain.json")["lost_signs"]
    rest = {s: full["lost"][s] - checks[s]["flagged"] - full["missed_by_the_check"]["lost"][s] for s in ("fr", "main", "second")}
    assert rest == {"fr": 11, "main": 0, "second": 0}
