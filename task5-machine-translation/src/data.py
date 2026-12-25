"""Load Parallel Global Voices, find the bad rows, and draw the fixed sample.

    python -m src.data          # check the data and compare with the saved sample (about 5 minutes and 3.4 GB of memory)
"""
import hashlib
import json
import os
import re
import unicodedata
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
CREDIT = ("Sentences from Parallel Global Voices (English-French), made by the NLP group of ILSP from "
          "Global Voices (https://globalvoices.org), CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/).")


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def load_corpus():
    """All pairs, in the order of the file. The row number is the row ID."""
    cfg = load_config()["data"]
    path = ROOT / "data" / "pgv.parquet"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = f"https://huggingface.co/datasets/{cfg['dataset']}/resolve/{cfg['revision']}/{cfg['file']}"
        print("Downloading", url)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError(f"{path} is not the expected file. Delete it and run again.")
    return pd.read_parquet(path)


def text_key(text):
    """Lower case, no accents, no punctuation: two texts with the same key count as duplicates."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", text).strip()


def _languages(texts):
    from py3langid.langid import MODEL_FILE, LanguageIdentifier

    detector = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
    return [detector.classify(t) for t in texts]


def wrong_language(texts, expected, probability):
    """True where the detector is sure that the text is in another language."""
    texts = list(texts)
    if len(texts) < 5000:
        found = _languages(texts)
    else:
        parts = [texts[k:k + 5000] for k in range(0, len(texts), 5000)]
        with ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) - 2))) as pool:
            found = [x for part in pool.map(_languages, parts) for x in part]
    return np.array([lang != expected and p >= probability for lang, p in found], dtype=bool)


def problems(corpus, cfg):
    """One boolean column per problem. Rows are never changed, only marked."""
    out = pd.DataFrame(index=corpus.index)
    en, fr = corpus.en.map(text_key), corpus.fr.map(text_key)
    words = corpus.en.str.split().str.len()
    out["empty"] = (en == "") | (fr == "")
    out["same_text"] = (en == fr) & ~out["empty"]
    out["repeated_english"] = en.duplicated(keep="first")
    out["repeated_french"] = fr.duplicated(keep="first")
    out["too_short"] = words < cfg["min_words"]
    out["too_long"] = words > cfg["max_words"]
    left = ~out.any(axis=1)                      # the detector is unreliable on very short text
    for side, lang in (("en", "en"), ("fr", "fr")):
        column = np.zeros(len(corpus), dtype=bool)
        column[left.to_numpy()] = wrong_language(corpus[side][left], lang, cfg["language_probability"])
        out[f"wrong_language_{side}"] = column
    return out


def draw_sample(good_ids, sizes, seed):
    """Pilot and evaluation rows, with no row in both."""
    order = np.random.default_rng(seed).permutation(np.asarray(good_ids))
    pilot, test = sizes["pilot"], sizes["evaluation"]
    return {"pilot": [int(i) for i in order[:pilot]], "evaluation": [int(i) for i in order[pilot:pilot + test]]}


def main():
    cfg, corpus = load_config(), load_corpus()
    bad = problems(corpus, cfg["cleaning"])
    good = corpus.index[~bad.any(axis=1)]
    sample = draw_sample(good, cfg["sample"], cfg["seed"])
    facts = {"rows": len(corpus), "exact_duplicate_pairs": int(corpus.duplicated().sum()),
             "marked": {c: int(bad[c].sum()) for c in bad}, "removed": int(bad.any(axis=1).sum()), "kept": len(good),
             "words_en_median": float(corpus.en.str.split().str.len().median()),
             "words_fr_median": float(corpus.fr.str.split().str.len().median()),
             "length_ratio_min_max": [round(float(x), 2) for x in
                                      (corpus.fr.str.len() / corpus.en.str.len()).agg(["min", "max"])],
             "wrong_language_examples": {side: [{"id": int(i), "en": corpus.en[i], "fr": corpus.fr[i]} for i in
                                                corpus.index[bad[f"wrong_language_{side}"]][:8]] for side in ("en", "fr")}}
    saved = RESULTS / "sample_ids.json"
    if saved.exists():
        old = read_json(saved)
        same = old["pilot"] == sample["pilot"] and old["evaluation"] == sample["evaluation"]
        print("Saved sample found again:", same)
        if not same:
            raise SystemExit("The sample differs from the saved one. Nothing was written.")
    else:
        write_json(saved, {"note": "Row numbers of the Parquet file, from 0. " + CREDIT, "seed": cfg["seed"],
                           **{k: cfg["data"][k] for k in ("dataset", "revision", "sha256")}, **sample})
        write_json(RESULTS / "data.json", {"credit": CREDIT, **facts})
    print(json.dumps({k: v for k, v in facts.items() if k != "wrong_language_examples"}, indent=1))


if __name__ == "__main__":
    main()
