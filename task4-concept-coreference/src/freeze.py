"""Write down every choice made on validation, for the single test run.

    python -m src.freeze     # before src.bonus, and again after it (it adds the choices of the bonus)
"""
from src.data import ROOT, read_json, write_json
from src.systems import SIMILARITIES

RESULTS = ROOT / "reports" / "results"
COMPARISONS = [("final", "general_mention_average"), ("final", "word_overlap"), ("final", "exact"),
               ("final_abbreviations", "final"),
               ("general_mention_average", "word_overlap"), ("general_mention_average", "exact"),
               ("general_mention_average", "general_mention_connected"),
               ("general_mention_average", "scientific_mention_average"),
               ("general_mention_average", "general_sentence_average")]

if __name__ == "__main__":
    if (RESULTS / "test.json").exists():
        raise SystemExit("The test was already run. The choices cannot change any more.")
    validation, ideas = read_json(RESULTS / "validation.json"), read_json(RESULTS / "ideas.json")
    epochs = {int(k.split("_")[-1]): v for k, v in ideas.items() if k.startswith("finetune_epoch")}
    epoch = max(epochs, key=lambda e: epochs[e]["all"]["f1"])
    chosen = {"final": {"what": "general model trained on SciCo, mention only, average linkage", "epoch": epoch,
                        "threshold": epochs[epoch]["threshold"]},
              "final_abbreviations": {"what": "secondary: idea 4 on top of the final system. Not kept on validation",
                                      "epoch": epoch, "threshold": ideas["abbreviations"]["threshold"]},
              "thresholds": {n: validation[n]["threshold"] for n in SIMILARITIES}, "comparisons": COMPARISONS}
    if (RESULTS / "bonus_validation.json").exists():
        chosen["bonus"] = read_json(RESULTS / "bonus_validation.json")["chosen"]
    write_json(RESULTS / "frozen.json", chosen)
    print({k: v for k, v in chosen.items() if k != "comparisons"})
