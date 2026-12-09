"""qa_core.py - extractive question answering, shared by the notebook, the CLI and the Streamlit app.

The one thing worth reading here is `candidates`: it turns raw start/end logits into answer spans
the careful way (context tokens only, valid (start, end) pairs, character offsets into the ORIGINAL
text, sliding windows for long passages).
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

# Single source of truth for the checkpoints used across the project.
MODELS = {
    "DistilBERT (cased)": "distilbert-base-cased-distilled-squad",
    "BERT-base (uncased)": "csarron/bert-base-uncased-squad-v1",
    "RoBERTa-base": "csarron/roberta-base-squad-v1",
    "ALBERT-base-v2": "twmkn9/albert-base-v2-squad2",  # trained on SQuAD 2.0; we never allow "no answer"
}


def load_qa(model_name: str, device: str | None = None):
    """Load a tokenizer + QA model. A *fast* tokenizer is required for character offsets."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    if not tok.is_fast:
        raise ValueError(f"{model_name}: needs a fast tokenizer (offset mappings)")
    model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(device).eval()
    return tok, model


@torch.inference_mode()
def candidates(tok, model, questions, contexts, *, max_length=384, stride=128, windows=True,
               n_best=20, max_answer_len=30, batch_size=32, top_k=1, fp16=None):
    """Return, for each (question, context), its `top_k` best answer spans.

    Each candidate is {"text", "start", "end", "score"} where start/end are character positions in
    the original context and score = start_logit + end_logit (higher is better).

    windows=True  : long contexts are split into overlapping windows (`stride` tokens of overlap)
                    and the best span over all windows wins.
    windows=False : the context is simply truncated to `max_length` tokens.
    """
    dev = model.device
    if fp16 is None:
        fp16 = dev.type == "cuda"
    results = []
    for i in range(0, len(questions), batch_size):
        qs = [q.strip() for q in questions[i:i + batch_size]]
        cs = list(contexts[i:i + batch_size])
        enc = tok(qs, cs, max_length=max_length, truncation="only_second",
                  stride=stride if windows else 0, return_overflowing_tokens=windows,
                  return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        owner = enc.pop("overflow_to_sample_mapping").tolist() if windows else list(range(len(qs)))
        seq_ids = [enc.sequence_ids(j) for j in range(len(offsets))]

        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=fp16):
            out = model(**{k: v.to(dev) for k, v in enc.items()})
        start_logits = out.start_logits.float().cpu().numpy()
        end_logits = out.end_logits.float().cpu().numpy()

        found = [dict() for _ in qs]  # per example: (char_start, char_end) -> candidate
        for j, ex in enumerate(owner):
            ctx_tokens = {t for t, s in enumerate(seq_ids[j]) if s == 1}
            if not ctx_tokens:
                continue
            s_log, e_log = start_logits[j], end_logits[j]
            mask = np.full(len(s_log), -1e9, dtype=np.float32)
            mask[list(ctx_tokens)] = 0.0  # question / special / padding tokens can never be answers
            best_s = np.argsort(s_log + mask)[::-1][:n_best]
            best_e = np.argsort(e_log + mask)[::-1][:n_best]
            for s in best_s:
                for t in best_e:
                    if s not in ctx_tokens or t not in ctx_tokens:
                        continue
                    if t < s or t - s + 1 > max_answer_len:
                        continue
                    a, b = offsets[j][s][0], offsets[j][t][1]
                    score = float(s_log[s] + e_log[t])
                    if (a, b) not in found[ex] or score > found[ex][(a, b)]["score"]:
                        found[ex][(a, b)] = {"start": a, "end": b, "score": score}

        for ex, cand in enumerate(found):
            ctx = cs[ex]
            ranked = sorted(cand.values(), key=lambda c: -c["score"])[:top_k]
            clean = []
            for c in ranked:
                raw = ctx[c["start"]:c["end"]]
                lead = len(raw) - len(raw.lstrip())  # some sentencepiece tokenizers include the space
                text = raw.strip()
                clean.append({"text": text, "start": c["start"] + lead,
                              "end": c["start"] + lead + len(text), "score": c["score"]})
            results.append(clean or [{"text": "", "start": 0, "end": 0, "score": float("-inf")}])
    return results


def answer(tok, model, question: str, context: str, top_k: int = 3, **kw):
    """Convenience wrapper for a single question; adds `prob`, a softmax over the returned candidates."""
    cands = candidates(tok, model, [question], [context], top_k=top_k, **kw)[0]
    scores = np.array([c["score"] for c in cands])
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    for c, p in zip(cands, probs):
        c["prob"] = float(p)
    return cands
