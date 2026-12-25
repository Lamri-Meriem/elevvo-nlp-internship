# Phase 1: Frame

## What I did
Defined the problem, the metric and the risks before choosing any model or
looking at the data.

## Problem
Given a question, evidence and one answer, output:
- a **score**: how likely the answer is not supported by the evidence
- a **"needs human review" flag**: on when the score passes a threshold

"Not supported" covers answers that contradict the evidence and answers that
add something it does not say. An answer that is true in the real world but
missing from the evidence is still flagged. I check support, not truth.

## Approach to test
1. Answer-length-only model: a check on the data, not a real detector.
2. TF-IDF: simple word-based baseline.
3. Pretrained NLI/cross-encoder: reads evidence and answer together.

## Metric
- Positive class: hallucinated (1).
- Priority: recall, because a missed hallucination reaches the person asking.
- Report precision, recall and F1 together.
- Threshold rule: on validation, take the highest recall that keeps precision at
  or above **70%**. This is my judgment call, see docs/decisions.md.

## Second evaluation: similar-length records
This was my idea. Besides the full data, I also score every model on records
whose two answers have a similar length, where length should not help.

- **Phase 4:** measure the length gap in each record, define "similar" before
  seeing any model score, and count how many records remain.
- **Phase 5:** run the length-only model on this subset. It should fall to about
  the no-skill level. If it does not, the subset is not matched well enough.
- **Phase 6:** report every model on the full validation set and on this subset,
  using the same threshold for both.
- **Phase 8:** report both views in the single final test run.

Limits: fewer records make scores less certain, the kept records may differ from
the rest, and other shortcuts such as writing style can remain.

## Risks
| Risk | How I handle it |
|---|---|
| Both answers of a record in different splits | Split by record, test with pytest |
| Different records sharing the same evidence | Check in Phase 4 |
| Model learns length or style, not support | Length-only model, similar-length evaluation |
| Answers too short for NLI to judge alone | Test joining question and answer |
| Evidence longer than the model's input limit | Measure how often it is cut |
| Hallucinations are AI-generated | State clearly that results may not transfer |
| Half the examples are hallucinated by design | State that real-world precision would differ |
| Some labels may be wrong | Look at examples in Phases 4 and 7 |

## What I learned
- Recall alone is misleading. On half-hallucinated data, flagging everything
  gives 100% recall, 50% precision and about 67% F1, so real models must
  clearly beat 67% F1.
- The threshold is a trade-off. Raising it usually cuts false alarms but can
  miss more hallucinations.
- A high score is not proof. If length alone scores almost as well as NLI, the
  data cannot show whether NLI checks the evidence.
