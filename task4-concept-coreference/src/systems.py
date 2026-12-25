"""Every way of making clusters that is compared in this project."""
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.cluster import build_trees, cut, group_labels
from src.embed import vectors
from src.metrics import words

RULES = {"alone": "every mention alone", "together": "all in one cluster", "exact": "same normalized text",
         "shuffled": "exact-string clusters, given to random mentions (must fail)"}
EMBEDDINGS = {f"{model}_{given}_{method}": (model, given == "sentence", method)
              for model in ("general", "scientific") for given in ("mention", "sentence")
              for method in ("connected", "average")}
SIMILARITIES = ["edit_distance", "word_overlap", *EMBEDDINGS]


def rule_labels(name, mentions, seed=42):
    if name == "alone":
        return np.arange(len(mentions))
    if name == "together":
        return group_labels(mentions, 0)
    exact = group_labels(mentions, mentions.norm).copy()
    if name == "shuffled":
        rng = np.random.default_rng(seed)
        for rows in mentions.groupby("topic", sort=False).indices.values():
            exact[rows] = rng.permutation(exact[rows])
    return exact


def edit_similarity(mentions):
    norm = mentions.norm.to_numpy()
    return lambda rows: process.cdist(norm[rows], norm[rows], scorer=Levenshtein.normalized_similarity)


def overlap_similarity(mentions):
    """Shared words divided by all words of the two mentions."""
    bags = [words(n) for n in mentions.norm]
    one = lambda a, b: len(a & b) / len(a | b) if a | b else 0.0
    return lambda rows: np.array([[one(bags[i], bags[j]) for j in rows] for i in rows])


def cosine_similarity(x):
    return lambda rows: x[rows] @ x[rows].T


def trees_for(name, mentions, split):
    """Merge trees of one similarity system."""
    if name == "edit_distance":
        return build_trees(mentions, edit_similarity(mentions), "average")
    if name == "word_overlap":
        return build_trees(mentions, overlap_similarity(mentions), "average")
    model, with_sentence, method = EMBEDDINGS[name]
    return build_trees(mentions, cosine_similarity(vectors(mentions, split, model, with_sentence)), method)


def frozen():
    """The final choices, all made on validation."""
    from src.data import ROOT, read_json
    return read_json(ROOT / "reports" / "results" / "frozen.json")


def mixed_similarity(mentions, x, weight):
    """Idea 3, not kept: weight x cosine similarity + (1 - weight) x word overlap."""
    cosine, overlap = cosine_similarity(x), overlap_similarity(mentions)
    if weight == 1:
        return cosine
    return lambda rows: weight * cosine(rows) + (1 - weight) * overlap(rows)


def final_vectors(mentions, split, long_forms=False):
    """Vectors of the final model (the general model trained on SciCo). long_forms is idea 4, not kept."""
    from src.abbrev import dictionaries, expand
    from src.finetune import load_finetuned
    from src.ideas import saved_vectors
    epoch, texts = frozen()["final"]["epoch"], list(mentions.text)
    if long_forms:
        known = dictionaries("test" if split == "test" else "validation")
        texts = [expand(t, known[k]) for t, k in zip(mentions.text, mentions.topic)]
    return saved_vectors(f"{split}_finetuned_{epoch}{'_long' if long_forms else ''}", texts, lambda: load_finetuned(epoch))


def final_labels(mentions, split, long_forms=False):
    x = final_vectors(mentions, split, long_forms)
    choice = frozen()["final_abbreviations" if long_forms else "final"]
    return cut(build_trees(mentions, cosine_similarity(x), "average"), choice["threshold"])
