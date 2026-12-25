# Phase 5: Baselines

## What I did
Wrote and tested the metrics, then ran simple models on validation. The threshold
rule is the highest recall with precision of at least 70%. The test set was not used.

## Results on validation
AUROC does not depend on a threshold, so it is the fairest way to compare. 0.5 is no
skill. The last column is the hardest view: similar length and no final full stop.

| Model | AUROC, all 1,999 records | AUROC, 116 similar-length records, no full stop |
|---|---|---|
| Flag everything | 0.50 | 0.50 |
| Length only | 0.97 | 0.56 [0.54, 0.58] |
| Full-stop rule | 0.97 | 0.50 |
| Not-copied rule | 0.97 | 0.94 [0.91, 0.97] |
| TF-IDF similarity | 0.41 | 0.75 [0.69, 0.80] |
| TF-IDF classifier | **0.99** | 0.90 [0.84, 0.94] |

Precision, recall and F1 on all validation records, with both thresholds:

| Model | 70% rule: P / R / F1 | Best F1: P / R / F1 |
|---|---|---|
| Flag everything | cannot reach 70% precision | 0.50 / 1.00 / 0.67 |
| Length only | 0.77 / 0.98 / 0.86 | 0.95 / 0.94 / 0.94 |
| Full-stop rule | 0.99 / 0.95 / 0.97 | same |
| Not-copied rule | 0.94 / 0.99 / 0.97 | same |
| TF-IDF similarity | cannot reach 70% precision | 0.50 / 1.00 / 0.67 |
| TF-IDF classifier | 0.71 / 0.99 / 0.82 | 0.99 / 0.95 / 0.97 |

![Baselines](figures/phase5_baselines.png)

**Takeaway:** length and the full stop stop working on similar-length records, but
checking whether the answer is copied from the evidence still works.

## The length-only model should have failed
It did very well, so I investigated before going on.
- On similar-length records it falls to 0.56, close to chance, as planned.
- The words that the TF-IDF classifier relies on show one reason. Words such as "is", "was"
  and "in" point to hallucinated answers, because those are written as sentences.
- I found a clue Phase 4 had missed. 94% of right answers are copied word for word
  from the evidence, against 1% of hallucinated ones. On similar-length records it is
  100% against 12%.

## What I learned
- The data can be almost solved without understanding it.
- The not-copied rule is the real bar for NLI. It uses the evidence, but would fail on
  correct answers written in other words, which this data hardly contains.
- The 70% rule makes strong models accept many false alarms to gain a little recall.
  On its own it can make a better model look worse on F1.
- The metric tests caught a real bug, a division by zero when nothing is flagged. It
  was fixed before any baseline ran.

## Limits
- The similar-length view has only 116 records, so its intervals are wide.
- That view controls length and the full stop, not copying or sentence style.
- The best-F1 threshold is a second view. The official threshold is the 70% rule.
