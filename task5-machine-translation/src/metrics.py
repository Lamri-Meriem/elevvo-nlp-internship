"""Corpus BLEU and chrF with SacreBLEU, and 95% intervals that resample sentences."""
import re

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

METRICS = {"bleu": BLEU, "chrf": CHRF}          # both with the default settings
TYPOGRAPHY = [(r"[’‘ʼ`´]", "'"), (r"[“”„«»]|''", '"'), (r"[\u00a0\u202f\u2009]", " "), (r"…", "..."), (r"[–—]", "-"),
              (r'"\s*([^"]*?)\s*"', r'"\1"'), (r"\s+", " ")]


def same_typography(text):
    """One style of quotes, apostrophes, dashes and spaces. Words are not touched."""
    for pattern, new in TYPOGRAPHY:
        text = re.sub(pattern, new, text)
    return text.strip()


class Scorer:
    """Keeps the counts of each sentence, so that corpus scores of any resample are exact and fast."""

    def __init__(self, outputs, references):
        if len(outputs) != len(references) or not outputs:
            raise ValueError("outputs and references must have the same length, and at least one sentence")
        self.metrics = {k: m() for k, m in METRICS.items()}
        self.stats = {k: np.array(m._extract_corpus_statistics(outputs, [references]), dtype=float)
                      for k, m in self.metrics.items()}
        self.size = len(outputs)
        self.signatures = {}
        for k, m in self.metrics.items():
            m.corpus_score(outputs, [references])   # the signature needs the number of references
            self.signatures[k] = str(m.get_signature())

    def score(self, rows=None):
        rows = slice(None) if rows is None else rows
        return {k: float(m._compute_score_from_stats(self.stats[k][rows].sum(axis=0).tolist()).score)
                for k, m in self.metrics.items()}

    def samples(self, draws):
        found = [self.score(rows) for rows in draws]
        return {k: np.array([f[k] for f in found]) for k in self.metrics}


def draws(size, count, seed):
    return np.random.default_rng(seed).integers(0, size, size=(count, size))


def interval(values):
    return [round(float(x), 4) for x in np.percentile(values, [2.5, 97.5])]


def wilson(count, total):
    """95% interval of a rate, correct for small counts."""
    if not total:
        return [0.0, 0.0]
    z, p = 1.959964, count / total
    middle, half = p + z * z / (2 * total), z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [round(float(max(0, x / (1 + z * z / total))), 4) for x in (middle - half, middle + half)]
