"""ROUGE F1 for each article, and 95% intervals that resample articles."""
import numpy as np

from src.text import sentences

NAMES = ("rouge1", "rouge2", "rougeLsum")
SETTINGS = {"package": "rouge-score 0.1.2", "metrics": list(NAMES), "value": "F1 of each article, then the mean, times 100",
            "stemmer": "Porter (use_stemmer=True)", "tokenizer": "default: lower case, only a-z and 0-9",
            "references_per_article": 1, "rougeLsum": "one sentence per line: NLTK Punkt for the summaries, one highlight per line "
                                                    "for the references"}


def one_per_line(summary):
    return summary if "\n" in summary else "\n".join(sentences(summary))


class Rouge:
    def __init__(self):
        from rouge_score.rouge_scorer import RougeScorer
        self.scorer = RougeScorer(list(NAMES), use_stemmer=True)

    def score(self, summaries, references):
        """Arrays of F1, precision and recall, one row per article and one column per metric."""
        if len(summaries) != len(references) or not summaries:
            raise ValueError("summaries and references must have the same length, and at least one article")
        found = [self.scorer.score(ref, one_per_line(s)) for s, ref in zip(summaries, references)]
        return {k: np.array([[getattr(f[n], a) for n in NAMES] for f in found])
                for k, a in (("f1", "fmeasure"), ("precision", "precision"), ("recall", "recall"))}


def draws(size, count, seed):
    return np.random.default_rng(seed).integers(0, size, size=(count, size))


def interval(values):
    return [round(float(x), 2) for x in np.percentile(values, [2.5, 97.5])]


def mean_and_interval(values, picks):
    """Mean of one value per article, with the interval over the resamples. Give a difference to compare two systems."""
    values = np.asarray(values, dtype=float)
    return {"score": round(float(values.mean()), 2), "interval": interval(values[picks].mean(axis=1))}


def table(f1, picks):
    return {n: mean_and_interval(100 * f1[:, i], picks) for i, n in enumerate(NAMES)}


def wilson(count, total):
    """95% interval of a rate, correct for small counts."""
    if not total:
        return [0.0, 0.0]
    z, p = 1.959964, count / total
    middle, half = p + z * z / (2 * total), z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [round(float(min(1, max(0, x / (1 + z * z / total)))), 4) for x in (middle - half, middle + half)]
