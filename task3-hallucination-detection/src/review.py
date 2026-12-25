"""Score one answer and say if a person should review it.

    python -m src.review "question" "evidence" "answer"
"""
import sys

import pandas as pd

from src.baselines import MODELS
from src.data import load_config
from src.evaluation import load_split


def review(rows, model):
    """Add the score and the flag. The flag is a request for review, not a verdict."""
    score = model.score(rows, "answer")
    return rows.assign(score=score, needs_human_review=score >= load_config()["review"]["threshold"])


def final_model():
    return MODELS[load_config()["review"]["model"]]().fit(load_split("train"))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    row = pd.DataFrame([sys.argv[1:]], columns=["question", "evidence", "answer"])
    result = review(row, final_model()).iloc[0]
    print(f"score: {result.score:.3f}\nneeds human review: {'yes' if result.needs_human_review else 'no'}")
