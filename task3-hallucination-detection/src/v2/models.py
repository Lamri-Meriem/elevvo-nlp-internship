"""The version 2 models: NLI with a template, and the combined model."""
import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.baselines import TfidfClassifier
from src.data import is_copied, strip_final_stop
from src.v2.data import CONFIG, FOLDER

CHUNK = 640  # pairs scored between two saves


def sentences(rows, kind):
    """The text NLI checks. The template removes the final full stop in both classes."""
    if kind == "template":
        return [CONFIG["template"].format(question=q.strip(), answer=strip_final_stop(a))
                for q, a in zip(rows.question, rows.answer)]
    column = {"question_answer": "answer", "question_answer_no_stop": "answer_no_stop"}[kind]
    return (rows.question.str.strip() + " " + rows[column]).tolist()


def nli_scores(nli, rows, kind, folder=FOLDER / "nli"):
    """1 - entailment for every row. Finished parts are saved, so a stopped run can go on.

    `nli` is a function that returns the model, called only if something is missing.
    """
    pairs = list(zip(rows.evidence, sentences(rows, kind)))
    unique = sorted(set(pairs), key=lambda p: (len(p[0]) + len(p[1]), p))
    folder.mkdir(parents=True, exist_ok=True)
    done = {}
    for i in range(0, len(unique), CHUNK):
        part = unique[i:i + CHUNK]
        path = folder / (hashlib.sha256(repr(part).encode()).hexdigest()[:24] + ".npy")
        if not path.exists():
            np.save(path, nli().predict([p for p, _ in part], [h for _, h in part])["entailment"])
        done.update(zip(part, np.load(path)))
        print(f"NLI {kind}: {min(i + CHUNK, len(unique))}/{len(unique)} pairs saved", flush=True)
    return 1 - np.array([done[p] for p in pairs], dtype=float)


def folds(rows):
    """(train rows, held-out rows) for each fold. Linked records stay in one fold."""
    return list(GroupKFold(CONFIG["folds"], shuffle=True, random_state=CONFIG["seed"])
                .split(rows, groups=rows.group_id))


def out_of_fold(rows, make=lambda: TfidfClassifier(evidence=True)):
    """Score every row with a model that never saw its group."""
    scores = np.full(len(rows), np.nan)
    for fit, held in folds(rows):
        scores[held] = make().fit(rows.iloc[fit]).score(rows.iloc[held], "answer")
    return scores


class Combined:
    """Logistic regression on the TF-IDF score, copied or not, and optionally NLI."""

    def __init__(self, use_nli):
        self.use_nli = use_nli

    def clues(self, rows, tfidf, nli):
        p = np.clip(tfidf, 1e-6, 1 - 1e-6)
        clues = [np.log(p / (1 - p)), is_copied(rows.answer, rows.evidence).astype(float)]
        return np.column_stack(clues + ([nli] if self.use_nli else []))

    def fit(self, rows, tfidf_out_of_fold, nli=None):
        self.model = LogisticRegression(max_iter=1000).fit(
            self.clues(rows, tfidf_out_of_fold, nli), rows.label)
        return self

    def score(self, rows, tfidf, nli=None):
        return self.model.predict_proba(self.clues(rows, tfidf, nli))[:, 1]


def nested_scores(rows, nli):
    """Out-of-fold scores on training for TF-IDF and both combined models."""
    names = ("tfidf_classifier", "combined_copying", "combined_copying_nli")
    scores = {n: np.full(len(rows), np.nan) for n in names}
    for fit, held in folds(rows):
        a, b = rows.iloc[fit].reset_index(drop=True), rows.iloc[held].reset_index(drop=True)
        inner = out_of_fold(a)
        tfidf = TfidfClassifier(evidence=True).fit(a).score(b, "answer")
        scores["tfidf_classifier"][held] = tfidf
        for name, use_nli in (("combined_copying", False), ("combined_copying_nli", True)):
            scores[name][held] = Combined(use_nli).fit(a, inner, nli[fit]).score(b, tfidf, nli[held])
    return scores
