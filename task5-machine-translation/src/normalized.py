"""The extra run with normalized punctuation in the source. Made after the main scores, to explain them.

    python -m src.normalized        # Kaggle output (or the saved outputs) -> normalized.json
"""
import re

from src.data import CREDIT, RESULTS, ROOT, load_config, read_json, write_json
from src.explain import QUOTED, RUNAWAY
from src.metrics import Scorer, draws, interval, same_typography

MODELS, SAVED = ("main", "second"), RESULTS / "normalized_outputs.json"


def main():
    cfg, data = load_config(), read_json(RESULTS / "translations.json")
    if not SAVED.exists():
        out = read_json(ROOT / "kaggle_work" / "normalized" / "output.json")
        assert out["evaluation_ids"] == [r["id"] for r in data["rows"]]
        write_json(SAVED, {"credit": CREDIT + " 'main' and 'second' are machine translations.",
                           "run": {k: out[k] for k in ("gpu", "torch", "transformers", "seconds", "reached_max_length")},
                           "source_changed": sum(a != r["en"] for a, r in zip(out["source"], data["rows"])),
                           "rows": [{"id": i, "main": m, "second": s} for i, m, s in zip(out["evaluation_ids"], out["main"], out["second"])]})
    saved = read_json(SAVED)
    pairs = [(r, n) for r, n in zip(data["rows"], saved["rows"], strict=True) if r["aligned"]]
    assert all(r["id"] == n["id"] for r, n in pairs)
    result = {"note": "Made after the main scores were seen. It does not replace them.", "sentences": len(pairs), "views": {}}
    picks = draws(len(pairs), 500, cfg["seed"])
    for view, clean in (("default", lambda t: t), ("same_typography", same_typography)):
        refs = [clean(r["fr"]) for r, _ in pairs]
        scorers = {(m, k): Scorer([clean(x[k][m]) for x in pairs], refs) for m in MODELS for k in (0, 1)}
        boots = {k: s.samples(picks) for k, s in scorers.items()}
        score = {k: s.score() for k, s in scorers.items()}
        change = lambda a, b: {k: {"score": round(score[b][k] - score[a][k], 2),
                                   "interval": [round(x, 2) for x in interval(boots[b][k] - boots[a][k])]} for k in ("bleu", "chrf")}
        result["views"][view] = {
            **{m: {"raw_source": {k: round(v, 2) for k, v in score[m, 0].items()},
                   "normalized_source": {k: round(v, 2) for k, v in score[m, 1].items()}, "change": change((m, 0), (m, 1))} for m in MODELS},
            "second_minus_main_normalized": change(("main", 1), ("second", 1))}
    quoted = [x for x in pairs if QUOTED.search(x[0]["en"])]
    result["quotes_dropped"] = {"sentences": len(quoted)} | {
        m: sum(not re.search(r"[“”\"«»„]|''", n[m]) for _, n in quoted) for m in MODELS}
    result["runaway_outputs"] = {m: sum(bool(RUNAWAY.search(n[m])) and not RUNAWAY.search(r["en"]) for r, n in pairs) for m in MODELS}
    write_json(RESULTS / "normalized.json", result)
    print(result)


if __name__ == "__main__":
    main()
