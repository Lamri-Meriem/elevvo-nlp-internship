import pandas as pd

from src.data import RESULTS, draw_sample, load_config, problems, read_json, text_key


def test_text_key():
    assert text_key("L’Été, c'est FINI !") == "l ete c est fini"


def test_problems_are_marked():
    long_en = "The people of this small town are waiting for the results of the election."
    long_fr = "Les habitants de cette petite ville attendent les résultats de cette élection."
    corpus = pd.DataFrame({"en": [long_en, long_en.upper(), "Two words", long_fr, "One more normal English sentence about the weather today."],
                           "fr": [long_fr, "Une autre phrase française tout à fait normale.", "Deux mots",
                                  "Encore une phrase écrite en français pour ce test.",
                                  "One more English sentence that was never translated at all."]})
    bad = problems(corpus, load_config()["cleaning"])
    assert not bad.loc[0].any()
    assert bad.repeated_english[1] and bad.too_short[2] and bad.wrong_language_en[3] and bad.wrong_language_fr[4]


def test_sample_is_fixed_and_without_overlap():
    sizes = {"pilot": 20, "evaluation": 100}
    a, b = draw_sample(range(1000), sizes, 42), draw_sample(range(1000), sizes, 42)
    assert a == b and len(set(a["pilot"]) | set(a["evaluation"])) == 120


def test_saved_sample():
    cfg, saved = load_config(), read_json(RESULTS / "sample_ids.json")
    assert saved["seed"] == cfg["seed"] and len(saved["pilot"]) == cfg["sample"]["pilot"]
    assert len(set(saved["evaluation"])) == cfg["sample"]["evaluation"]
    assert not set(saved["pilot"]) & set(saved["evaluation"])
    assert "CC BY 3.0" in saved["note"]
