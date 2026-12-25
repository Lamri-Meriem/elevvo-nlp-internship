"""Download SciCo, recover the mentions and load one split.

    python -m src.data      # download the three Parquet files and check them
"""
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SPLITS = ("train", "validation", "test")
GOLD = ["cluster", "hard_10", "hard_20"]


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def download():
    """Get the pinned Parquet files and check their checksums."""
    cfg = load_config()["data"]
    RAW.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = RAW / f"{split}.parquet"
        if not path.exists():
            url = (f"https://huggingface.co/datasets/{cfg['dataset']}/resolve/"
                   f"{cfg['revision']}/default/{split}/0000.parquet")
            urllib.request.urlretrieve(url, path)
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != cfg["sha256"][split]:
            raise SystemExit(f"{path} has checksum {found}, not the pinned one. Delete it and retry.")


def normalize(text):
    """Lower case, punctuation as spaces, single spaces."""
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in text).split())


def span_text(tokens, start, end):
    """Mention text. The end is inclusive in SciCo, so [34, 35] is two words."""
    return " ".join(tokens[start:end + 1])


def read_raw(split):
    return pd.read_parquet(RAW / f"{split}.parquet")


def paper_id(metadata, doc):
    """The paper's Semantic Scholar id. One paper in five or six has it only at the end of the url."""
    return (metadata["paper_sha"][doc] or metadata["url"][doc].rstrip("/").split("/")[-1]
            or metadata["title"][doc] or None)


def build_mentions(raw):
    """One row per mention, in the order of flatten_mentions.

    In one test topic (1034) the flat offsets point one paragraph too far. The `mentions`
    field gives the place inside the paragraph, so it is used to correct them (docs/decisions.md, 3).
    """
    rows = []
    for t in raw.itertuples():
        starts = np.cumsum([0] + [len(p) for p in t.tokens])
        for i, ((flat_start, _, cluster), (par, a, b, _)) in enumerate(zip(t.flatten_mentions, t.mentions)):
            start, end = int(starts[par] + a), int(starts[par] + b)
            u, v = next((u, v) for u, v in t.sentences[par] if u <= a < v)
            rows.append({"topic": int(t.id), "mention": i, "text": span_text(t.flatten_tokens, start, end),
                         "sentence": " ".join(t.tokens[par][u:v]), "paragraph": int(par),
                         "paper": paper_id(t.metadata, int(t.doc_ids[par])) or f"unknown-{t.id}-{t.doc_ids[par]}", "start": start, "end": end,
                         "offset_fixed": bool(flat_start != start),
                         "cluster": int(cluster), "source": t.source,
                         "hard_10": bool(t.hard_10), "hard_20": bool(t.hard_20)})
    m = pd.DataFrame(rows)
    m["norm"] = m.text.map(normalize)
    return m


def load_split(split, final=False):
    """Mentions of one split. The test answers are only given to the final script."""
    m = build_mentions(read_raw(split))
    if split == "test" and not final:
        m = m.drop(columns=GOLD)
    return m


def load_relations(split, final=False):
    """{topic: [(parent cluster, child cluster), ...]}"""
    if split == "test" and not final:
        raise SystemExit("The test relations are only for the final script.")
    return {int(t.id): [(int(p), int(c)) for p, c in t.relations] for t in read_raw(split).itertuples()}


def write_json(path, value, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"separators": (",", ":")} if compact else {"indent": 1}
    path.write_text(json.dumps(value, ensure_ascii=False, **kw) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    download()
    for s in SPLITS:
        print(s, len(load_split(s)), "mentions")
