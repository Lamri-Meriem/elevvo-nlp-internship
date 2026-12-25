"""The saved results must agree with each other. These tests score nothing new and need no article."""
import numpy as np
import pytest

from src.data import RESULTS, draw, load_config, read_json
from src.rouge import NAMES, draws, mean_and_interval


def saved(name):
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} is not there yet")
    return read_json(path)


def test_sample_is_the_fixed_draw():
    ids, cfg, data = saved("sample_ids.json"), load_config(), saved("data.json")["news"]
    assert ids["test_rows"] == draw(data["rows"]["test"], cfg["sample"]["test"], ids["seed"]) and ids["seed"] == cfg["seed"]
    assert len(set(ids["test_ids"])) == 3000 and not set(ids["test_ids"]) & set(ids["pilot_ids"])


def test_bills_kept_apart():
    ids = saved("billsum_ids.json")
    assert not set(ids["validation_rows"]) & set(ids["training_rows_removed"])
    assert ids["training_rows_used"] <= 18949 - len(ids["validation_rows"]) - len(ids["training_rows_removed"])


@pytest.mark.parametrize("scores,rows,summary,base", [("per_article.json", "ids", "metrics.json", "lead3"),
                                                      ("billsum_per_bill.json", "rows", "billsum.json", "before")])
def test_scores_match_the_score_of_each_text(scores, rows, summary, base):
    """Each text is saved with one decimal, so the means can differ by 0.05 at most."""
    each, view = saved(scores), saved(summary)["views"]["all"]
    for s, cells in view["scores"].items():
        values = np.array(each[s])
        assert len(values) == len(each[rows]) == view["texts"]
        for i, m in enumerate(NAMES):
            assert abs(values[:, i].mean() - cells[m]["score"]) < 0.06
            if s != base:
                assert abs((values[:, i] - np.array(each[base])[:, i]).mean() - view[f"minus_{base}"][s][m]["score"]) < 0.06


def test_main_interval_again():
    each, metrics, cfg = saved("per_article.json"), saved("metrics.json"), load_config()
    values = np.array(each["bart"])[:, 1]
    again = mean_and_interval(values, draws(len(values), cfg["evaluation"]["bootstrap_samples"], cfg["seed"]))
    assert np.allclose(again["interval"], metrics["views"]["all"]["scores"]["bart"]["rouge2"]["interval"], atol=0.06)


def test_truncated_articles_are_the_long_ones():
    each, metrics = saved("per_article.json"), saved("metrics.json")
    long = [i for i, t in zip(each["ids"], each["tokens"]) if t > 1024]
    assert long == each["truncated_ids"] and len(long) == metrics["truncation"]["truncated"]
    assert metrics["views"]["article fits"]["texts"] + metrics["views"]["article truncated"]["texts"] == len(each["ids"])


def test_controls():
    scores = saved("metrics.json")["views"]["all"]["scores"]
    r2 = {s: v["rouge2"]["score"] for s, v in scores.items()}
    assert r2["wrong_reference"] < 2 < r2["random3"] < r2["lead3"] < r2["oracle"]
    flags = saved("checks.json")["flags"]["lead3"]
    assert flags["any_number_or_name"]["summaries"] == 0


def test_flagged_ids_match_the_counts():
    checks = saved("checks.json")
    for s, by_check in checks["flagged_ids"].items():
        for k, ids in by_check.items():
            assert len(set(ids)) == checks["flags"][s][k]["summaries"]


def test_reading_counts():
    from src.reading import parse
    data = saved("reading.json")
    notes, flags = parse(RESULTS / "reading_notes.txt"), parse(RESULTS / "flags_notes.txt")
    assert len(notes) == data["sample"]["read"] == 40
    assert sum(v["verdict"] == "error" for v in notes.values()) == data["sample"]["with_an_error"]
    for k, v in data["flags"].items():
        mine = [x for key, x in flags.items() if key.startswith(k + ":")]
        assert len(mine) == v["read"] and sum(x["verdict"] == "error" for x in mine) == v["real_errors"]


def test_no_full_text_in_the_results():
    """Only IDs, scores and short extracts are published."""
    for path in RESULTS.glob("*.json"):
        def longest(value):
            if isinstance(value, str):
                return len(value.split())
            if isinstance(value, dict):
                value = list(value.values())
            return max((longest(v) for v in value), default=0) if isinstance(value, list) else 0
        assert longest(read_json(path)) < 60, path.name


def test_review_only_adds_errors_to_the_first_reading():
    path = RESULTS / "reading.json"
    if not path.exists():
        pytest.skip("not read yet")
    first, later = read_json(path)["sample"], read_json(path)["sample_after_the_review"]
    assert first["read"] == later["read"] == 40
    assert later["with_an_error"] == sum(later["by_type"].values()) >= first["with_an_error"]


def test_kinds_of_numbers_cover_every_flagged_bill():
    path = RESULTS / "bill_checks.json"
    if not path.exists():
        pytest.skip("not checked yet")
    for kinds in read_json(path)["numbers_not_in_the_bill"].values():
        assert max(kinds["year"], kinds["other_number"]) <= kinds["any"] - kinds["only_list_numbers"] <= kinds["year"] + kinds["other_number"]
