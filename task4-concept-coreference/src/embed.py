"""Sentence embeddings of the mentions, saved so a restart loses nothing.

    python -m src.embed validation               # four files, finished ones are skipped
    python -m src.embed train mention general    # only one of them
"""
import os
import time

import numpy as np

from src.data import ROOT, load_config

FOLDER = ROOT / "data" / "embeddings"


def texts_for(mentions, model, with_sentence):
    """The mention alone, or the mention followed by its sentence."""
    if not with_sentence:
        return list(mentions.text)
    joiner = load_config()["models"][model]["joiner"]
    return [t + joiner + s for t, s in zip(mentions.text, mentions.sentence)]


def load_model(model):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(os.cpu_count())
    cfg = load_config()["models"][model]
    return SentenceTransformer(cfg["name"], revision=cfg.get("revision"), device="cpu")


def encode(net, texts):
    """Vectors of length 1, so a dot product is the cosine similarity."""
    unique = list(dict.fromkeys(texts))
    vectors = net.encode(unique, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    place = {t: i for i, t in enumerate(unique)}
    return np.asarray(vectors, dtype=np.float32)[[place[t] for t in texts]]


def vectors(mentions, split, model, with_sentence, net=None):
    """Read the saved vectors, or make them. split is only the name of the saved file."""
    path = FOLDER / f"{split}_{model}_{'sentence' if with_sentence else 'mention'}.npy"
    if path.exists():
        saved = np.load(path)
        if len(saved) == len(mentions):
            return saved
    start = time.time()
    made = encode(net or load_model(model), texts_for(mentions, model, with_sentence))
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + ".part.npy")
    np.save(part, made)
    part.replace(path)          # so a half-written file is never read
    print(f"{path.name}: {len(made)} mentions in {time.time() - start:.0f}s", flush=True)
    return made


if __name__ == "__main__":
    import sys

    from src.data import load_split
    split, given, model = (sys.argv[1:] + ["validation", None, None][len(sys.argv) - 1:])[:3]
    rows = load_split(split)
    for g in [given] if given else ["mention", "sentence"]:
        for m in [model] if model else ["general", "scientific"]:
            vectors(rows, split, m, g == "sentence")
