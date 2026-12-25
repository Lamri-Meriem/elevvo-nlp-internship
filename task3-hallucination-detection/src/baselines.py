"""Simple models. Run on validation:  python -m src.baselines <name> ..."""
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data import is_copied, word_count
from src.evaluation import (headline, load_split, pick_thresholds, report, save_results,
                            save_scores, score_rows, show)

WORDS = r"(?u)\b\w+\b"  # also keeps one-letter words; punctuation is dropped


class FlagEverything:
    def fit(self, train): return self
    def score(self, rows, column): return np.ones(len(rows))


class LengthOnly(FlagEverything):
    def score(self, rows, column): return word_count(rows[column]).to_numpy(float)


class FullStopRule(FlagEverything):
    def score(self, rows, column): return rows[column].str.rstrip().str.endswith(".").to_numpy(float)


class NotCopied(FlagEverything):
    """Flag answers that are not found word for word in the evidence."""
    def score(self, rows, column):
        return (~is_copied(rows[column], rows.evidence)).astype(float)


def similarity(vectorizer, left, right):
    a, b = vectorizer.transform(left), vectorizer.transform(right)
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


class TfidfSimilarity:
    def fit(self, train):
        # each evidence appears twice, once per answer, so keep one copy
        texts = train.drop_duplicates("record_id")
        self.vectorizer = TfidfVectorizer(token_pattern=WORDS).fit(texts.evidence)
        return self

    def score(self, rows, column):
        return 1 - similarity(self.vectorizer, rows[column], rows.evidence)


class TfidfClassifier:
    """Logistic regression on the answer's words, with or without the evidence."""

    def __init__(self, evidence):
        self.evidence = evidence

    def features(self, rows, column):
        words = self.answers.transform(rows[column])
        if not self.evidence:
            return words
        split = self.overlap.build_analyzer()
        share = [np.mean([w in seen for w in ws]) if ws else 0.0 for ws, seen in
                 ((split(a), set(split(e))) for a, e in zip(rows[column], rows.evidence))]
        numbers = np.column_stack([similarity(self.overlap, rows[column], rows.evidence),
                                   similarity(self.overlap, rows[column], rows.question), share])
        return hstack([words, csr_matrix(numbers)]).tocsr()

    def fit(self, train):
        texts = train.drop_duplicates("record_id")
        self.answers = TfidfVectorizer(token_pattern=WORDS, ngram_range=(1, 2), min_df=2).fit(train.answer)
        self.overlap = TfidfVectorizer(token_pattern=WORDS).fit(texts.evidence)
        self.model = LogisticRegression(max_iter=1000).fit(self.features(train, "answer"), train.label)
        return self

    def score(self, rows, column):
        return self.model.predict_proba(self.features(rows, column))[:, 1]


MODELS = {
    "flag_everything": FlagEverything,
    "length_only": LengthOnly,
    "full_stop_rule": FullStopRule,
    "not_copied_rule": NotCopied,
    "tfidf_similarity": TfidfSimilarity,
    "tfidf_classifier": lambda: TfidfClassifier(evidence=True),
    "tfidf_answer_only": lambda: TfidfClassifier(evidence=False),
}


def main(names):
    from src.tracking import log_run
    train, validation = load_split("train"), load_split("validation")
    results = {}
    for name in names:
        start = time.time()
        model = MODELS[name]().fit(train)
        scores = score_rows(model.score, validation)
        seconds = time.time() - start
        save_scores(scores, "validation", name)
        results[name] = {**report(validation, scores, pick_thresholds(validation, scores)),
                         "seconds": seconds}
        log_run(f"{name}-validation", {"model": name, "split": "validation"},
                headline(results[name]), seconds)
    save_results(results, "validation")
    show(results)


if __name__ == "__main__":
    main(sys.argv[1:])
