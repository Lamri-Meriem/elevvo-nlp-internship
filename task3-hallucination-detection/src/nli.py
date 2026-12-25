"""Pretrained NLI cross-encoder. Score = 1 - P(evidence entails the answer)."""
import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import ROOT, load_config

MAX_TOKENS = 512


class Nli:
    def __init__(self):
        c = load_config()["nli"]
        torch.set_num_threads(4)  # one per physical core
        where = {"revision": c["revision"], "cache_dir": ROOT / "models"}
        self.tokenizer = AutoTokenizer.from_pretrained(c["model"], **where)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            c["model"], dtype=torch.float32, **where).eval()
        self.names = [self.model.config.id2label[i].lower() for i in range(3)]
        if set(self.names) != {"entailment", "neutral", "contradiction"}:
            raise ValueError(f"unexpected labels: {self.names}")

    def token_counts(self, premises, hypotheses):
        ids = self.tokenizer(list(premises), list(hypotheses))["input_ids"]
        return np.array([len(i) for i in ids])

    @torch.inference_mode()
    def predict(self, premises, hypotheses, batch_size=16):
        """Return {label name: probability array}. Identical pairs are run once."""
        pairs = list(zip(premises, hypotheses))
        unique = sorted(set(pairs), key=lambda p: len(p[0]) + len(p[1]))
        done = {}
        for i in range(0, len(unique), batch_size):
            batch = unique[i:i + batch_size]
            # if a pair is too long, only the evidence is cut, never the answer
            inputs = self.tokenizer([p for p, _ in batch], [h for _, h in batch], padding=True,
                                    truncation="only_first", max_length=MAX_TOKENS,
                                    return_tensors="pt")
            probs = self.model(**inputs).logits.softmax(-1).numpy()
            done.update(zip(batch, probs))
            if i // batch_size % 40 == 0:
                print(f"{i + len(batch)}/{len(unique)} pairs", flush=True)
        table = np.array([done[p] for p in pairs])
        return {name: table[:, i] for i, name in enumerate(self.names)}


def hypotheses(rows, column, with_question):
    """The text NLI checks: the answer alone, or the question followed by it."""
    if with_question:
        return (rows.question.str.strip() + " " + rows[column]).tolist()
    return rows[column].tolist()
