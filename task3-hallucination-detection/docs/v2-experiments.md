# Version 2 experiments

The setup, success rules and limits are in docs/v2-plan.md. Each entry has the hypothesis
first, written before any version 2 model was run.

## Idea 1: a 90% precision minimum
- **My hypothesis (2026-12-24, before any run):** review cost falls clearly.
- **Reasoning:** many fewer false alarms for a few new misses.
- **Known before:** 90% precision allows at most 222 false alarms on validation, so false
  alarms must fall. The number of new misses is the open question.
- **Result (validation, TF-IDF classifier retrained on 4,445 records):**

| | False alarms | Misses | Precision | Recall | Review cost |
|---|---|---|---|---|---|
| 70% rule, all records | 785 | 12 | 0.72 | 0.994 | 905 |
| **90% rule, all records** | 217 | 34 | 0.90 | 0.983 | **557** |
| 70% rule, hard cases | 119 | 11 | 0.50 | 0.92 | 229 |
| **90% rule, hard cases** | 2 | 15 | 0.98 | 0.89 | **152** |

  Cost difference: -348 [-435, -243] on all records, -77 [-112, -30] on hard cases.
- **Conclusion:** succeeds, and my hypothesis is supported. 568 fewer false alarms for 22
  more misses.
- **Limit:** the gain on hard cases comes from yes/no records (112 false alarms, then 0). On the
  19 copied cases, misses go from 11 to 15. The yes/no win comes from the wording, not from
  checking the evidence (see the short yes/no check).

## Idea 2: a full sentence for NLI
- **My hypothesis (2026-12-24, before any run):** AUROC rises a little, by less than 0.05.
- **Reasoning:** the sentence is clearer, but the NLI model is still very small.
- **What it means for the success rule:** the rule asks for a gain of at least 0.05. If my
  hypothesis is right, idea 2 fails the rule and the combined model uses the version 1
  input.
- **Result (validation, AUROC):**

| | Version 1 input | Template | Difference |
|---|---|---|---|
| All 1,999 records | 0.62 | 0.69 | +0.07 [0.06, 0.08] |
| 132 hard cases | 0.50 | 0.50 | -0.00 [-0.05, 0.04] |

- **Conclusion:** succeeds under the rule. My hypothesis was wrong: the gain is larger than
  0.05. The combined model therefore uses the template.
- **Limits:** on hard cases NLI stays at no skill, and removing the final full stop alone changes
  nothing there (+0.00 [-0.01, 0.02]). I did not test the full stop alone on all records. NLI
  alone is still far too weak to use: with 90% precision it misses 1,667 of 1,999.

## Idea 3: a combined model
- **My hypothesis (2026-12-24, before any run):** it beats the not-copied rule on all
  records and on hard cases.
- **Reasoning:** the not-copied rule fails on yes/no answers and on wrong names copied from
  the text, and the other clues can help there.
- **Known before:** length alone separates the yes/no cases, so a win there does not show
  that the model checks the evidence.
- **Result (validation, 90% rule):**

| Model | False alarms, all | Misses, all | Review cost, all | Review cost, hard cases |
|---|---|---|---|---|
| **Not-copied rule** | 119 | 19 | **309** | 302 |
| TF-IDF + copying + NLI | 189 | 17 | 359 | 282 |
| TF-IDF + copying | 191 | 17 | 361 | 282 |
| TF-IDF classifier | 217 | 34 | 557 | **152** |

| TF-IDF + copying, cost difference | All records | Hard cases |
|---|---|---|
| Against the TF-IDF classifier | -196 [-295, -115] | +130 [110, 159] |
| Against the not-copied rule | +52 [16, 82] | -20 [-50, 0] |

![Review cost on validation](../reports/v2/figures/validation_review_cost.png)

**Takeaway:** the not-copied rule costs least on all records, but not on hard cases. NLI alone is
left out of the chart, because its cost is above 16,000.

- **NLI is not kept:** it changes AUROC on hard cases by -0.001 [-0.002, 0.000].
- **Conclusion:** fails, and my hypothesis is not supported. The combined model beats the
  TF-IDF classifier on all records, but it is clearly worse than the not-copied rule there.
  On hard cases it is clearly worse than the TF-IDF classifier, and not clearly better than
  the not-copied rule.
- **Why, in simple words:** it learned "copied means safe", the risk written in the plan. So it
  flags 112 right "yes" or "no" answers again, and misses 17 of the 19 copied hallucinations.
- **Choice under the plan's rule:** the not-copied rule, with the lowest review cost.
- **With other costs, for information only:** the not-copied rule is also lowest with 5 (214,
  against 274 for the best combined model) and with 20 (499 against 529).
- **Copied cases, training and validation together (54 records), for information only:** AUROC is
  0.54 to 0.58 for TF-IDF, NLI and the combined models, and 0.66 [0.57, 0.74] for length only.

## Short yes/no check
- **Setup:** 49 validation records where the hallucinated answer starts with the opposite
  word. It is cut to that one word. For information only.
- **Hypothesis:** none was written.
- **Result (49 records, AUROC):** every model is between 0.49 and 0.54, and every 95% interval
  includes 0.5.
- **What it means:** once both answers are one word, no model shows that it can tell right from
  wrong using the evidence. The set is small, so a weak skill could be missed.

## Idea 4: a stronger checker, MiniCheck
- **Added after ideas 1 to 3,** when their validation results were known. Plan and success rule:
  docs/v2-idea4-plan.md.
- **My hypothesis (2026-12-24, before any score):** it beats guessing on the hard cases, but the
  not-copied rule still wins on all records.
- **Checks before the run:** all passed. Kaggle and laptop scores of the small NLI model differ by at
  most 0.000004 on 200 answers. MiniCheck gives the scores of its model card. All steps used about
  0.17 GPU hours.
- **Result on hard cases** (0.5 is guessing, 95% interval in brackets):

| Copied, AUROC | Training (35 records) | Validation (19 records) |
|---|---|---|
| **MiniCheck** | 0.67 [0.54, 0.79] | 0.72 [0.59, 0.85] |
| Small NLI | 0.57 [0.49, 0.66] | 0.58 [0.46, 0.71] |
| TF-IDF classifier | 0.56 [0.45, 0.68] | 0.57 [0.45, 0.68] |
| Length only | 0.69 [0.56, 0.81] | 0.61 [0.49, 0.73] |
| Not-copied rule | 0.50 | 0.50 |

| Short yes/no, balanced AUROC | Training (137 records) | Validation (49 records) |
|---|---|---|
| **MiniCheck** | 0.69 [0.63, 0.74] | 0.67 [0.57, 0.77] |
| Small NLI | 0.48 [0.44, 0.53] | 0.53 [0.43, 0.61] |
| TF-IDF classifier | 0.46 [0.41, 0.51] | 0.48 [0.41, 0.54] |
| Length only | 0.50 | 0.50 |
| Not-copied rule | 0.50 | 0.49 |

  TF-IDF scores on training records come from models that never saw them.

![Hard cases](../reports/v2/figures/idea4_hard_cases.png)

**Takeaway:** on one-word yes/no answers, only MiniCheck beats guessing.

- **Result on all 1,999 validation records, 90% rule:**

| Model | AUROC | False alarms | Misses | Review cost |
|---|---|---|---|---|
| **Not-copied rule** | 0.97 | 119 | 19 | **309** |
| MiniCheck | 0.83 | 105 | 1,050 | 10,605 |
| Small NLI | 0.69 | 36 | 1,667 | 16,706 |

  MiniCheck costs 10,296 more than the not-copied rule [9,794, 10,834]. The not-copied rule is also
  far cheaper with a miss cost of 5 or 20. MiniCheck's AUROC is 0.14 higher than the small NLI
  model's [0.13, 0.15].
- **Conclusion:** idea 4 succeeds under its rule, and both parts of my hypothesis are supported.
  MiniCheck beats guessing on both hard checks, and the not-copied rule still wins on all records.
- **Limits:**
  - On copied cases, MiniCheck is not clearly better than length alone: -0.02 [-0.19, 0.15] on
    training and +0.11 [-0.06, 0.29] on validation. The short yes/no check is the stronger result.
  - A score near 0.68 is better than guessing but still weak: about 1 comparison in 3 is wrong.
  - I did not repeat the short yes/no check with the wrong evidence. So I cannot say how much comes
    from reading the evidence, and how much from facts or passages MiniCheck already knew.
  - The idea was added after ideas 1 to 3. The new test set has not been used to confirm it.

## Wrong-evidence test for MiniCheck
- **Follow-up to idea 4.** Plan and verdict rule: docs/v2-wrong-evidence-plan.md.
- **My hypothesis (2026-12-24, before any score):** the 0.68 falls close to 0.5, because MiniCheck
  needs the right text.
- **Result** (0.5 is guessing, 95% interval in brackets, average of five swaps):

| Check | Records | Right evidence | Wrong evidence | Fall |
|---|---|---|---|---|
| **Short yes/no, training (decides)** | 137 | 0.69 [0.63, 0.74] | 0.53 [0.49, 0.58] | 0.16 [0.10, 0.21] |
| Short yes/no, validation | 49 | 0.67 [0.57, 0.77] | 0.50 [0.44, 0.56] | 0.16 [0.05, 0.28] |
| Copied, training | 35 | 0.67 [0.54, 0.79] | 0.49 [0.41, 0.55] | 0.18 [0.05, 0.32] |
| Copied, validation | 19 | 0.72 [0.59, 0.85] | 0.48 [0.36, 0.59] | 0.24 [0.06, 0.44] |

- **Conclusion:** supported, under the rule fixed before the run. Without the right text, MiniCheck
  goes back to about guessing. So its skill on these hard cases seems to come from the evidence, not
  from facts it already knew. This also helps with the open limit of idea 4.
- **Limits:** the wrong evidence is usually about another topic, so this is an easy test. MiniCheck
  seems to use the evidence, but 0.67 to 0.69 is still a weak skill. The final run below confirms that
  it beats guessing only weakly (0.63, 41 records), and did not repeat the wrong-evidence test.

## Final run on the new test set
- **Frozen before the run:** docs/v2-freeze.md. No hypothesis was written for this run, only the three
  planned questions.
- **Result (1,498 records):** the not-copied rule gives 70 false alarms, 8 misses and a review cost of
  150. TF-IDF costs 300 with the 90% rule and 655 with the 70% rule, MiniCheck 7,495 and the small
  NLI model 12,525.
- **Planned questions:** all three answers are yes. The not-copied rule is clearly the cheapest, idea 1
  holds, and MiniCheck beats guessing on the short yes/no check, but only just: 0.63 [0.501, 0.757] on
  41 records.
- **On the 130 hard cases,** the not-copied rule is clearly worse than TF-IDF, and the gain of idea 1 is
  not clear there: 18 [-48, 75].
- The full tables are in reports/final-v2.md.
