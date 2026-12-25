# Phase 6: Experiments

## What I did
Compared TF-IDF with a small pretrained NLI model, then ran the three tests chosen in
Phase 3. Hypotheses were logged first, in docs/experiments.md. Everything here is on
validation. The test set was not used.

Two things were settled before any NLI result was seen: how the NLI tests are built
(decision 11) and the extra "equal copying" subset (decision 12).

## Main result
AUROC, with 95% intervals. 0.5 is no skill.

| Model | All 1,999 records | 116 similar-length, no full stop | 138 equal-copying |
|---|---|---|---|
| Length only | 0.97 | 0.56 [0.54, 0.58] | 0.98 [0.96, 0.99] |
| Full-stop rule | 0.97 | 0.50 | 0.95 [0.91, 0.97] |
| Not-copied rule | 0.97 | 0.94 [0.91, 0.97] | 0.50 |
| TF-IDF similarity | 0.41 | 0.75 [0.69, 0.80] | 0.10 [0.07, 0.14] |
| TF-IDF, answer only | 0.97 | 0.61 [0.56, 0.65] | 0.99 [0.98, 1.00] |
| TF-IDF classifier | 0.99 | 0.90 [0.84, 0.94] | 0.88 [0.83, 0.93] |
| NLI, answer alone as input | 0.46 | 0.58 [0.53, 0.63] | 0.32 [0.26, 0.38] |
| NLI, question and answer | 0.62 | 0.71 [0.66, 0.76] | 0.51 [0.45, 0.56] |
| NLI, sentence by sentence | 0.47 | 0.59 [0.53, 0.65] | 0.42 [0.36, 0.49] |

![Models](figures/phase6_models.png)

**Takeaway:** the NLI model scores far below word matching on both views.

With the 70% precision rule, on all validation records:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| TF-IDF classifier | 0.71 | 0.99 | 0.82 |
| TF-IDF, answer only | 0.70 | 0.98 | 0.82 |
| NLI, question and answer | 0.70 | 0.42 | 0.52 |
| NLI, sentence by sentence | 0.70 | 0.19 | 0.30 |
| NLI, answer alone as input | 0.70 | 0.12 | 0.20 |

The same thresholds on the 116 similar-length records, original answers:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Not-copied rule | 1.00 | 0.88 [0.81, 0.94] | 0.94 [0.90, 0.97] |
| TF-IDF classifier | 0.64 [0.60, 0.68] | 0.91 [0.84, 0.96] | 0.75 [0.71, 0.78] |
| NLI, question and answer | 0.77 [0.68, 0.87] | 0.38 [0.29, 0.46] | 0.51 [0.42, 0.58] |

The TF-IDF classifier falls below 70% precision there.

## The three tests
| Test | Hypothesis | Verdict |
|---|---|---|
| A. Answer only | The answer alone scores nearly as well | **Supported** on all records: 0.97 against 0.99. On similar-length records, evidence adds 0.29 [0.23, 0.35] |
| B. Wrong evidence | Scores change mostly for right answers | **Partly supported:** +0.25 for right answers, but also +0.18 for hallucinated ones |
| C. Sentence by sentence | It may do worse than whole evidence | **Supported:** AUROC is lower by 0.15 [0.14, 0.16] |

- **B shows that NLI does read the evidence.** With the wrong evidence, it almost never
  says "supported". So its weak score is not caused by ignoring the evidence.
- **C fits the two-sentence check.** 29 of 40 training questions needed two or more
  sentences, in a quick automated check that was not manually verified.

## When copying cannot help
In the equal-copying subset, both answers are copied from the evidence or neither is.
- NLI is at chance, and 0.47 [0.41, 0.53] below length-only.
- The best models there never see the evidence. 112 of the 138 records are yes/no
  questions, so they only need to spot a short "yes" or "no".
- So no model has shown that it checks the evidence once copying is removed.
- The part where both answers are copied has 19 records. It is too small, so I draw
  no conclusion from it.

## Why NLI does badly here
- For right answers, its top output is neutral 45%, contradiction 30% and entailment
  25%. A question followed by "yes" or a name is not a normal statement.
- Many hallucinated answers are full sentences that repeat the evidence and change one
  detail, or are true but do not answer the question. NLI often calls them supported.
- I tested one small model, without training it on my data. A larger or fine-tuned
  one could do better. This is not a result about NLI in general.

## Problems I met
- The wrong-evidence program crashed while saving its summary. The scores were already
  saved, so I fixed it and rebuilt the summary without running the model again.
- MiniCheck was not run, because I limited this phase to one small NLI model.

## Checks
All 47 pytest checks pass. NLI took 19 minutes on all of validation, and 32 minutes
sentence by sentence.
