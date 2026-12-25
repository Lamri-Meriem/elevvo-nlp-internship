"""Config, files, cleaning and sampling. Also used inside the Kaggle notebooks.

    python -m src.data        # downloads the test split and confirms that the same sample comes out
"""
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
DATA = ROOT / "data"


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(dataset, revision, name):
    """The pinned revision fixes the content. Tries three times, and never leaves half a file."""
    target = DATA / dataset.split("/")[1] / name.replace("/", "_")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{name}", part)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(5)
        part.rename(target)
    return target


def load_split(cfg, split):
    import pandas as pd
    d = cfg["data"]
    parts = [pd.read_parquet(download(d["dataset"], d["revision"], f)) for f in d["files"][split]]
    return pd.concat(parts, ignore_index=True)


def clean(text):
    """One space between words. No word is changed."""
    return re.sub(r"\s+", " ", text).strip()


def clean_article(text):
    return clean(text)


def clean_reference(text):
    """One highlight per line, which ROUGE-Lsum needs. No word is changed."""
    return "\n".join(line for line in (clean(x) for x in text.split("\n")) if line)


def draw(size, count, seed):
    """Sorted row numbers of a random sample."""
    return sorted(int(i) for i in np.random.default_rng(seed).choice(size, count, replace=False))


def main():
    cfg = load_config()
    saved = read_json(RESULTS / "sample_ids.json")
    test = load_split(cfg, "test")
    rows = draw(len(test), cfg["sample"]["test"], cfg["seed"])
    assert rows == saved["test_rows"] and [test.id[i] for i in rows] == saved["test_ids"]
    print(f"Test split: {len(test):,} articles. The sample of {len(rows):,} is the same as the saved one.")


if __name__ == "__main__":
    main()
