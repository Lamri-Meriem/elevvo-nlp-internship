"""Runs on Kaggle, not on the laptop (docs/v2-idea4-plan.md). MODE is set before the upload.

check: small NLI on 200 claims, MiniCheck's own example, and its speed on 100 claims.
full:  MiniCheck on every claim. No label is present here, so no metric can be computed.
"""
import glob
import json
import os
import platform
import subprocess
import sys
import time

START = time.time()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
MODE = "check"
MINICHECK = ("lytang/MiniCheck-Flan-T5-Large", "96eafd01cee2d16cf81aaa2fb226b14f422a37b3")
CODE = "b58b9fa69acbd1015ec970fa65dd752413a053d2"
SMALL = ("cross-encoder/nli-deberta-v3-xsmall", "a150876415327c80daeff35ca6f68f5ed8cf5c24")

import pandas as pd
import torch
import transformers

table = pd.read_parquet(glob.glob("/kaggle/input/**/claims.parquet", recursive=True)[0])
assert torch.cuda.is_available(), "no GPU"


def small_nli(rows):
    """The same steps as src/nli.py, on the GPU."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(SMALL[0], revision=SMALL[1])
    model = AutoModelForSequenceClassification.from_pretrained(
        SMALL[0], revision=SMALL[1], dtype=torch.float32).eval().cuda()
    names = {v.lower(): k for k, v in model.config.id2label.items()}
    scores = []
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            b = rows.iloc[i:i + 16]
            x = tokenizer(b.evidence.tolist(), b.claim.tolist(), padding=True, truncation="only_first",
                          max_length=512, return_tensors="pt").to("cuda")
            scores += (1 - model(**x).logits.softmax(-1)[:, names["entailment"]]).cpu().tolist()
    return scores


def load_minicheck():
    """The authors' own package, pinned to one version, with the pinned model."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    f"minicheck @ git+https://github.com/Liyan06/MiniCheck.git@{CODE}"], check=True)
    import nltk
    from huggingface_hub import HfApi
    for name in ("punkt", "punkt_tab"):
        nltk.download(name, quiet=True)
    assert HfApi().model_info(MINICHECK[0]).sha == MINICHECK[1], "the model has changed"
    from minicheck.minicheck import MiniCheck
    return MiniCheck(model_name="flan-t5-large", cache_dir="/tmp/ckpts")


out = {"mode": MODE, "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                  "transformers": transformers.__version__,
                                  "gpu": torch.cuda.get_device_name(0)}}
if MODE == "check":
    rows = table[table.match_check]
    pd.DataFrame({"claim_id": rows.claim_id, "score": small_nli(rows)}).to_csv("small_nli.csv", index=False)

t = time.time()
scorer = load_minicheck()
out["load_seconds"] = time.time() - t
doc = "A group of students gather in the school library to study for their upcoming final exams."
_, card, _, _ = scorer.score(docs=[doc, doc], claims=["The students are preparing for an examination.",
                                                      "The students are on vacation."])
out["card_scores"] = [float(c) for c in card]

rows = table[table.speed_check] if MODE == "check" else table
t = time.time()
_, support, chunks, _ = scorer.score(docs=rows.evidence.tolist(), claims=rows.claim.tolist())
out["seconds_per_claim"] = (time.time() - t) / len(rows)
out["valid_values"] = bool(pd.Series(support).between(0, 1).all())
out["claims"], out["most_chunks"] = len(rows), max(len(c) for c in chunks)
if MODE == "full":
    pd.DataFrame({"claim_id": rows.claim_id, "support": support}).to_csv("minicheck.csv", index=False)
out["seconds_so_far"] = time.time() - START
with open("check.json" if MODE == "check" else "full.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
