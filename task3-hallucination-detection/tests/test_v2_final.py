"""Checks on the final version 2 run. They never score the new test set."""
import pytest

import src.v2.final as final
from src.v2.data import load_dev


def test_frozen_thresholds_are_the_validation_ones():
    frozen = final.read("frozen.json")
    assert frozen["thresholds"] == final.thresholds_from_validation()
    assert frozen["main_model"] == "not_copied_rule" and frozen["compared_with"] == final.COMPARED


def test_refuses_a_second_run(tmp_path, monkeypatch):
    used = tmp_path / "final_test.json"
    used.write_text("{}")
    monkeypatch.setattr(final, "RESULT_FILE", used)
    with pytest.raises(SystemExit, match="already used"):
        final.load_new_test()


def test_refuses_uncommitted_choices(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "RESULT_FILE", tmp_path / "none.json")
    monkeypatch.setattr(final.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": " M src/x.py"})())
    with pytest.raises(SystemExit, match="Commit the final choices"):
        final.load_new_test()


def test_claims_have_every_answer_once_and_no_label_order():
    rows, short = final.prepare(load_dev("validation").assign(main_part=True))
    table = final.to_score(rows, short)
    assert len(table) == 3998 + 98 and table.claim_id.is_unique
    assert abs(table.sort_values("claim_id").label.autocorr()) < 0.05


def test_the_rehearsal_repeats_the_saved_validation_results():
    if not (final.FOLDER / "minicheck.csv").exists():
        pytest.skip("needs the saved MiniCheck scores")
    assert "repeats" in final.rehearse()
