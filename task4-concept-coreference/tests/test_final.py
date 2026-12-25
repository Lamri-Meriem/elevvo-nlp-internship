"""The final script runs once, and its outputs are complete."""
import subprocess

import pandas as pd
import pytest

from src import final
from src.data import ROOT, read_json

RESULTS = ROOT / "reports" / "results"


def test_refuses_a_second_run(tmp_path, monkeypatch):
    (tmp_path / "test.json").write_text("{}")
    monkeypatch.setattr(final, "RESULTS", tmp_path)
    with pytest.raises(SystemExit, match="already used"):
        final.check_ready()


def test_refuses_uncommitted_choices(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "RESULTS", tmp_path)
    fake = subprocess.CompletedProcess([], 0, stdout=" M config.yaml\n")
    monkeypatch.setattr(final.subprocess, "run", lambda *a, **k: fake)
    with pytest.raises(SystemExit, match="Commit"):
        final.check_ready()


def test_every_mention_is_in_one_cluster():
    m = pd.DataFrame({"topic": [1, 1, 1, 2], "mention": [0, 1, 2, 0], "text": list("abca"), "paper": list("wxyz"),
                      "start": [0, 3, 6, 0], "end": [1, 4, 6, 0]})
    out = final.cluster_output(m, [5, 6, 5, 7])
    assert [[x["mention"] for x in c] for c in out[0]["clusters"]] == [[0, 2], [1]]
    assert sum(len(c) for t in out for c in t["clusters"]) == 4


@pytest.mark.skipif(not (RESULTS / "frozen.json").exists(), reason="nothing is frozen yet")
def test_frozen_thresholds_are_the_validation_ones():
    chosen, validation = read_json(RESULTS / "frozen.json"), read_json(RESULTS / "validation.json")
    for name, t in chosen["thresholds"].items():
        curve = validation[name]["curve"]
        assert t == validation[name]["threshold"] == max(curve, key=lambda c: c["f1"])["threshold"]


@pytest.mark.skipif(not (RESULTS / "clusters_test.json").exists(), reason="the test was not run yet")
def test_saved_clusters_are_complete():
    for name in ("clusters_test.json", "clusters_exact_test.json"):
        topics = read_json(RESULTS / name)
        ids = [(t["topic"], m["mention"]) for t in topics for c in t["clusters"] for m in c]
        assert len(topics) == 200 and len(ids) == len(set(ids)) == 10423
