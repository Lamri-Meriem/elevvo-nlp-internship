# Phase 7: Errors

## What I did
Counted the mistakes on validation, with the 70% precision thresholds. The
test set was not used. The counts come from all 1,999 validation records. The descriptions
of causes come from a quick look at example errors that was not manually verified.

A **false alarm** is a right answer that was flagged. A **miss** is a hallucinated answer
that was not flagged.

| Model | False alarms | Misses |
|---|---|---|
| TF-IDF classifier | 830 | 12 |
| Not-copied rule | 119 | 19 |
| NLI, question and answer | 358 | 1,162 |

## TF-IDF classifier
**1. Right answers copied from the evidence, but flagged anyway: 711 of 830 false alarms.**
The 70% rule pushes the threshold very low (0.03) to gain a little recall.
- Record 7426. Question: the surfing destination near the wreck of the Ada and Ethel.
  Right answer: "Seal Rocks". Score 0.04, so it is flagged.

**2. Yes/no answers: 112 of 830.** It flags 112 of the 113 right "yes" or "no" answers.
- Record 8770. "Are The Lone Ranger and Kidnapped both movies?" Right answer: "yes".

**3. Wrong names or dates taken from the evidence: all 12 misses.** Eleven are copied word
for word. The twelfth mixes two dates.
- Record 6716. Who wrote the script? Right: "Jeff Nathanson". Hallucinated: "Frank
  Abagnale", the person the film is about.
- Record 7815. Right: "July 1994". Hallucinated: "March 1994", mixing March 1995 and
  July 1994.

This is the most worrying group. The answers look right and only understanding the
question can catch them.

## NLI
**1. Right short answers read as a contradiction or as unsettled: 358 false alarms.** The
top output is contradiction for 211 and neutral for 147. 43 are yes/no answers.
- Record 6511. Right answer: "12 December 1875", which is in the evidence. Score 0.997.

**2. Hallucinated answers rated as supported: 439 of 1,162 misses.** Some are true
sentences that do not answer the question. Others change one detail.
- Record 4773. Asked who the interviewer is. Hallucinated: "The interviewer for 'A Wild
  Pear' is Canadian." True, but not an answer. Score 0.02.

**3. Suspected, but not enough: 520 misses score 0.9 or more.** The threshold is 0.994,
because NLI also gives very high scores to right answers.
- Record 1460. "Ice Cube was the former Death Row Records co-owner..." Score 0.97.

**4. Evasive answers:** NLI misses 10 of the 15 hallucinated answers found with words
such as "uncertain" or "unknown". TF-IDF misses none, because of their wording.

Groups 2 and 3 do not overlap. Group 4 can overlap with both.

## Errors by answer length (bonus)
![Errors by answer length](figures/phase7_errors_by_answer_length.png)

**Takeaway:** the TF-IDF classifier flags longer right answers far more often, while NLI
misses more than half of the hallucinated answers at every length.

| Words in the answer | TF-IDF false alarms | TF-IDF misses | NLI false alarms | NLI misses |
|---|---|---|---|---|
| 1 | 25% | 20% (3 of 15) | 22% | 60% (9 of 15) |
| 2 | 39% | 19% (6 of 32) | 17% | 53% (17 of 32) |
| 3 | 50% | 10% (3 of 29) | 15% | 52% (15 of 29) |
| 4 to 5 | 84% | 0% | 12% | 62% |
| 6 to 10 | 89% (32 of 36) | 0% | 11% (4 of 36) | 58% |
| 11 or more | 100% (6 of 6) | 0% | 17% (1 of 6) | 58% |

The TF-IDF classifier has learned "long means hallucinated". Groups with fewer than
about 40 answers are too small for firm conclusions.

## Errors by evidence length (bonus)
| Evidence, words | TF-IDF false alarms | TF-IDF misses | NLI false alarms | NLI misses |
|---|---|---|---|---|
| Up to 40 | 47% | 0.6% | 21% | 55% |
| 41 to 52 | 45% | 0.4% | 16% | 60% |
| 53 to 67 | 40% | 0.4% | 18% | 59% |
| Over 67 | 35% | 1.0% | 17% | 60% |

Evidence length matters much less than answer length. TF-IDF gives fewer false alarms
on longer evidence.

## Labels to judge: not fully reviewed by hand
NLI rates 224 of the 1,999 hallucinated answers as supported, with a probability of at
least 0.9. A random 30 of them are in docs/labels-to-judge.md. Each needs a
verdict: "model wrong", "label debatable" or "unclear".
- No verdict is given here, so I do not know how many labels are debatable.
- Some examples show why a manual review is needed. In record 9404, the question is who starred
  in Bullitt. "Robert Vaughn" is labelled hallucinated, but the evidence lists Robert
  Vaughn among the stars.
- The sample was picked because NLI and the label disagree. It cannot give the share of
  wrong labels in the whole dataset.

## What I learned
- The two models fail in opposite ways. TF-IDF flags too much, NLI misses too much.
- TF-IDF's few misses are the hardest cases: a wrong name copied from the evidence.
- The not-copied rule gives 119 false alarms instead of 830, for 7 more misses.
- A "needs human review" flag is the right output. None of these scores is a verdict.
