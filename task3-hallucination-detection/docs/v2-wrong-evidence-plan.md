# Version 2: wrong-evidence test for MiniCheck

**Status (2026-12-24): written and committed before any wrong-evidence score exists.** It is a
follow-up to idea 4, so I already know MiniCheck's scores with the right evidence.

## The question
MiniCheck beats guessing on the short yes/no check (about 0.68). Does it really use the evidence,
or does it already know the answers?

**The test:** give it the evidence of another record. If it needs the right text, its score should
fall to guessing.

**My hypothesis:** the 0.68 falls close to 0.5, because it needs the right text.

## Setup
- **Same hard cases as idea 4:** copied (35 training and 19 validation records) and short yes/no
  (137 and 49). Same model, code, claims and official input. Only the evidence changes.
- **The wrong evidence** comes from another record of the same split, never from a linked
  record. Both answers of a record get the same wrong evidence.
- **Five different swaps** (seeds 42 to 46), so that one lucky or unlucky swap does not decide. The
  score is the average over the five.
- 2,400 claims, about 5 GPU minutes. Uploaded to a private Kaggle dataset without labels. The
  new test set is not used.

## How I judge it, fixed now
The short yes/no check decides, with the balanced AUROC of idea 4. The training records decide
because there are more of them. Validation is shown separately.

| Verdict | What must be true |
|---|---|
| **Supported** | On training, the fall is clear (its 95% interval is above 0), the wrong-evidence score is between 0.45 and 0.55, and its interval includes 0.5. On validation, the score also falls |
| **Partly supported** | On training, the fall is clear, but another condition fails |
| **Not supported** | On training, the fall is not clear |

Copied cases are shown in the same way, for information, because there are few of them.

## Limits, written before any score
- Wrong evidence is usually about another topic, so this is an easy test.
- If the score falls, MiniCheck uses the evidence. That does not mean it uses it well.
- The result changes no threshold and no choice for the final test.
