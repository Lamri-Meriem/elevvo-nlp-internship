# Version 2 plan: improve the detector

**Status (2026-12-24): approved, before any model was run for version 2.** I accepted the
choices marked "to review", asked for the short yes/no check (section 10), and added the
review cost with 5 and 20 (section 7). My hypotheses are in docs/v2-experiments.md. The record counts below come from reading the train and validation files. The
used test rows were not loaded.

Nothing here changes once the first model runs.

## 1. What version 2 tries to fix
Version 1 had three problems (reports/final.md):
- The final model gave 831 false alarms on the test set, because the 70% precision
  minimum is low.
- NLI was weak (AUROC 0.63), maybe because "question + short answer" is not a real
  sentence.
- No model showed that it checks the evidence once copying cannot help.

## 2. Keeping version 1 unchanged
- All work is on the git branch `v2`.
- Version 2 gets its own places: `src/v2/`, `data/v2/`, `reports/v2/` and
  `docs/v2-experiments.md`. It may read version 1 files but never writes to them.
- A check compares the version 1 code, reports and result files with `master`. It must
  find no difference.
- The old test set is never loaded, scored or used for training.

## 3. The new final test set
**Where it comes from:** the 6,002 version 1 training records.

| Step | Records left |
|---|---|
| Version 1 training records | 6,002 |
| Remove records already read one by one, with their linked records | 5,931 |
| Remove groups with a record explored in Phase 4 | **2,332 can be used** |

- **Already read:** 46 records, which are the 6 read in Phase 4 and the 40 in
  docs/two-sentence-check.md. With their linked records, that makes 71.
- **Explored in Phase 4:** their labels were counted when I chose the similar-length
  definition. Version 1 kept them out of its test set, so I do the same.
- **Linked records stay together:** records that share a question, the evidence or an
  evidence sentence move as one group.

**The new test set has two parts:**

| Part | Records | Used for |
|---|---|---|
| Main part | about 1,500, picked at random (seed 42) | results on all records |
| Hard part | all 130 usable hard cases | results on hard cases only |

- The main part gets the same mix as validation for length group, shared evidence and
  damaged text. I checked that this is possible.
- Some hard cases will be in both parts. The others are only in the hard part, so they do
  not make the main part harder than normal.
- **Training keeps about 4,450 records.** All models are trained again without the new test
  records. Validation stays the same (1,999 records).
- It is used **once**, at the end, after the final choices are committed.

**Limits of the new test set**
- It is not completely new. Version 1 models were trained on these records, so the old
  saved model cannot be scored on it. Only retrained models can.
- The ideas in this plan came after I saw the version 1 test results.
- Some early counts, such as the full-stop share, used all 10,000 records.
- It is still HaluEval, with errors made on purpose. It says nothing about real model
  mistakes.
- Only 15 of its hard cases are copied hallucinations. That is too few for a conclusion.
- Training is smaller than before (about 4,450 instead of 6,002), so models may get a
  little worse.

## 4. The hard cases
A record is a hard case when at least one of these is true:
- **Copied:** its hallucinated answer appears word for word in the evidence, ignoring case
  and punctuation.
- **Yes/no:** its right answer is exactly "yes" or "no".

Both answers of the record are scored, so precision and recall can be measured.

| Records | Copied | Yes/no | **All hard cases** | Worst-case 95% margin on recall |
|---|---|---|---|---|
| Training (after removing the new test) | 35 | 288 | **323** | - |
| Validation | 19 | 113 | **132** | about 9 points |
| New test | 15 | 115 | **130** | about 9 points |
| **Total** | **69** | **516** | **585** | |

No record is in both groups.

**Warnings, written before any run**
- **Copied cases are too few alone.** With 19 records the margin is about 22 points. I show the
  numbers but draw no conclusion. Version 1 used the same rule (fewer than 96 records is
  too small).
- **Yes/no cases still have a shortcut.** In all 113 validation records, the hallucinated answer is
  longer than "yes" or "no". A model can win here by looking at length alone.
- **This set is almost the same as the "equal copying" view of version 1.** So I already
  know some validation results on that view: AUROC 0.99 for answer-only TF-IDF, 0.98 for
  length only, 0.88 for the TF-IDF classifier and 0.51 for NLI.
- **The not-copied rule fails here by design.** It misses every copied hallucination and
  flags nearly every "yes" or "no".

## 5. The three ideas
### Idea 1: a 90% precision minimum
**In simple words:** at 70%, up to 3 flags in 10 can be wrong. At 90%, only 1 in 10. The
model is the same, but it flags only when it is more certain.

- **Compare:** the retrained TF-IDF classifier with the 70% rule and with the 90% rule.
- The other models also get a 90% threshold. If a model cannot reach 90%, I say so.
- **Known in advance:** with 1,999 hallucinated answers, 90% precision allows at most 222
  false alarms. So false alarms must fall. The open question is how many more
  hallucinations are missed.

### Idea 2: give NLI a full sentence
**In simple words:** NLI was made to compare sentences. "Who wrote the book? Anna Reed" is
not a sentence, so I put it in one.

- **Fixed template:** `The answer to the question "{question}" is "{answer}".`
- **Example:** The answer to the question "Who wrote the book?" is "Anna Reed".
- Every answer gets the same template, right or hallucinated. The final full stop of the
  answer is removed in both classes.
- Only this one template is tried. Trying many and keeping the best would fit validation
  by luck.
- **Compare:** with the saved version 1 NLI scores on validation. On hard cases I also
  score the old input without the final full stop, to see if that change alone matters.

### Idea 3: a combined model
**In simple words:** three clues vote, and a small logistic regression learns how much to
trust each one.

| Clue | What it adds |
|---|---|
| TF-IDF classifier score | the wording of the answer and its overlap with the evidence |
| Copied or not (0 or 1) | whether the answer is word for word in the evidence |
| NLI score | whether the evidence seems to support the answer |

- **Two versions:** TF-IDF + copying, and TF-IDF + copying + NLI. The difference shows what
  NLI really adds.
- **NLI input:** the template if idea 2 succeeds, otherwise the version 1 input.
- Default settings, no tuning.
- **Risk known in advance:** most copied answers are right. The model may learn "copied
  means safe" and miss even more copied hallucinations.

**How I avoid leakage**
- **The problem:** TF-IDF gives scores that are too good on records it was trained on. The
  combined model would then trust TF-IDF too much.
- **The solution, out-of-fold scores:** cut training into 5 parts, with linked records
  together. Score each part with a TF-IDF model trained on the other 4. The combined model
  learns only from these scores.
- Then TF-IDF is trained once on all training records, to score validation and test.
- NLI is not trained on my data and the copying rule learns nothing, so they do not need
  this.
- Validation only chooses the threshold and the NLI input. The new test chooses nothing.
- pytest checks that no linked group is in two folds or two splits, and that no new test
  record is used in training.

## 6. How results are shown
- **Every model is shown on two views:** all records and hard cases. Hard cases are
  also split into copied and yes/no.
- **Same threshold on both views.** It is chosen on all validation records.
- **Numbers:** precision, recall, F1, AUROC, false alarms, misses and review cost (section 7).
- **Uncertainty:** 95% intervals from 1,000 re-draws of linked groups. Two models are always
  compared on the same re-draws.
- **Also shown:** the not-copied rule, length only and answer-only TF-IDF, because a new
  model must beat simple rules.
- **Extra look at copied cases, used for no decision:** AUROC on the 35 training and 19
  validation copied cases together, with out-of-fold scores for the training ones.

## 7. The success rule, fixed before any run
**Review cost:** `false alarms + 10 x misses`. Lower is better.

This says that one missed hallucination is as bad as 10 false alarms. It is my judgment
call, not a standard. It stops the version 1 problem, where the rule accepted 711 more
false alarms to avoid 7 misses.

**For information only:** I also show the cost with 5 and with 20 instead of 10. Only 10
decides anything.

For reference, these are version 1 costs on validation, already known when I wrote this
rule: 950 for the final model (830 + 10 x 12) and 309 for the not-copied rule (119 + 10 x 19).

"Clearly" below means that the whole 95% interval of the difference is on the good side
of zero.

| Idea | It succeeds only if, on validation |
|---|---|
| 1. 90% minimum | Review cost is clearly lower than with 70% on all records, and not clearly higher on hard cases |
| 2. NLI template | AUROC on all records is clearly higher **and** the gain is at least 0.05, and AUROC is not clearly lower on hard cases |
| 3. Combined model | Review cost is clearly lower than **both** the TF-IDF classifier (90%) and the not-copied rule, on all records **and** on hard cases |

- **Does NLI help?** NLI stays in the combined model only if it clearly raises AUROC on hard
  cases compared with TF-IDF + copying. Otherwise the simpler version is used.
- **What I may claim:** I do not say that a model "checks the evidence" just because it wins
  on yes/no cases, since length alone can do that.
- **Final model:** among models with at least 90% precision, the lowest review cost on all
  validation records. If the difference from a simpler model is not clear, the simpler one
  wins. The final model can be the not-copied rule. From simplest to least simple: length
  only, not-copied rule, answer-only TF-IDF, TF-IDF classifier, TF-IDF + copying, NLI, and
  TF-IDF + copying + NLI.
- **If an idea fails, I report it as failed.** I do not change the rule, the template or the
  cost afterwards.
- **On the new test:** the same comparisons, once, with thresholds from validation. The
  result is reported whatever it shows.

## 8. Time on my CPU
Based on version 1: NLI scored 4,230 pairs in 19.4 minutes, about 0.28 seconds each. I plan
0.30 seconds for the template because it is a bit longer.

| Step | Answers to score | Time |
|---|---|---|
| Build the split and run the checks | - | about 1 min |
| NLI template on validation | 3,998 | about 20 min |
| NLI old input without full stop, hard cases | 264 | about 1 min |
| NLI on training, for the combined model | about 8,900 | about 45 min |
| TF-IDF, 5 folds, combined models | - | about 8 min |
| Intervals and charts | - | about 5 min |
| **Before the final test** | | **about 1 h 20** |
| Final test, once, with both NLI inputs | about 3,100 x 2 | about 30 min |
| **Total** | | **about 1 h 50** |

- **It could take about 3 hours.** In version 1, similar sentence-by-sentence runs took 20
  and 32 minutes, so speed can change by 1.6 times.
- NLI scores are saved in small parts, so a shutdown does not lose the work.
- No new tool, download or paid service is needed.

## 9. Order of work after approval
1. Write my hypotheses in docs/v2-experiments.md and commit them with this plan (done).
2. Build the new split and its pytest checks. Stop if a check fails.
3. Run ideas 1, 2 and 3 on validation, in this order, then the short yes/no check.
4. Show the validation results and wait for my OK.
5. Commit the final choices, then run the new test set once.
6. Write reports/v2/final.md. Never push.

## 10. Short yes/no check, for information only
**What it is.** In 49 of the 113 validation yes/no records, the hallucinated answer starts
with the opposite word, such as "No, Saosin formed after...". I cut it to just "No".
Then both answers have one word, and length gives no clue.
- **Why it is useful:** it is the only check here where a model must use the evidence to
  win.
- **Limits:** 49 records is small (a margin of about 14 points), and the short answers
  are edited by me.
- **Cost:** less than 1 minute. It would decide nothing.
