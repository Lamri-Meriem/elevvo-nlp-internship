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
