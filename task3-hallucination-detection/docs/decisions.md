# Decisions

What I chose, what I rejected, and why.

## 1. Minimum precision of 70% (Phase 1, 2026-12-24)

**Decision:** on validation, choose the threshold with the highest recall that
keeps precision at or above 70%.

**Whose call:** my judgment call. It is
not a standard, and it does not come from a paper or from my data.

**Why:**
- Recall comes first, because a missed hallucination reaches the person asking, while a
  false alarm only costs a reviewer some time.
- Precision still needs a minimum, or reviewers will stop trusting the flags.
- Flagging everything already gives 50% precision on half-hallucinated data, so
  the minimum has to be clearly higher.
- At 70%, at most 3 in 10 flags are false alarms on validation.

**Limits:**
- Test precision may land slightly below 70%.
- If real data has fewer hallucinations than HaluEval, precision will be lower
  at the same threshold.
- If no threshold reaches 70% for a model, I report that. I do not quietly
  lower the minimum.

## 2. Tests to run: A, B and C, in that order (Phase 3, 2026-12-24)

**Decision:** run these three tests, in this order.
- **A. Answer-only TF-IDF:** the model never sees the evidence.
- **B. Wrong-evidence NLI:** the evidence is swapped with another question's.
- **C. Sentence-by-sentence NLI against whole evidence:** small sample first.

**Whose call:** my choice.

**My reasons:**
- A and B come first, to know whether a good score can be trusted. A shows
  whether the answer alone gives clues. B shows whether NLI really reads the
  evidence.
- C tests my hypothesis that single sentences may do worse, because some
  questions need two sentences together.

**If time gets short:** drop C first.

**Not chosen now:** D, small MiniCheck (355M), stays optional.

**Kept in the plan, whatever happens to the tests:**
- The required comparison of TF-IDF against NLI.
- The length-only model.
- The similar-length evaluation.

**Limits:**
- A can show that clues exist, but does not remove them.
- B may be easy to pass, because swapped evidence is often about another topic.
- C costs about one NLI run per evidence sentence. I have not timed it yet.

## 3. "Similar length" means within 1 word (Phase 4, 2026-12-24)

**Decision:** a record is in the similar-length subset when the word counts of its
two original answers differ by at most 1. Words are split on spaces. This is fixed
before any model has been run.

**Secondary check only:** the stricter "same word count" subset.

**Whose call:** my choice.

**Why:** length stays close to chance, and there are twice as many records as with
the same-count option.

| Option | Records | Hallucinated longer / same / shorter | Length-only, words | Length-only, characters | Full-stop rule |
|---|---|---|---|---|---|
| Same count (secondary) | 292 | 0 / 162 / 0 | 50.0% | 54.6% | 67.0% |
| **Within 1 word (chosen)** | 584 | 120 / 162 / 27 | 53.9% | 57.4% | 73.1% |
| Within 2 words | 939 | 289 / 162 / 36 | 62.5% | 64.0% | 80.8% |

- The last three columns are balanced accuracy, where 50% is chance. The length
  scores use the best cutoff on the same records, so they are slightly optimistic.
- "Records" uses all 10,000 records. The other columns use 5,004 records that are
  barred from the test set.

**Limits:**
- The subset is small: about 117 records in validation and in test. The worst-case
  95% margin on recall is about 9 points.
- Always show the uncertainty for this subset, and do not claim a winner on small
  gaps.
- Length is close to chance, not exactly at chance.

## 4. Final full stop: keep it, and also report without it (Phase 4, 2026-12-24)

**Decision:**
- Main results use the original answers.
- The similar-length evaluation is reported twice: with the original answers, and
  with the final full stop removed from every answer, in both classes.

**Whose call:** my choice.

**Why:** on all 10,000 records, 95.1% of hallucinated answers end with a full stop,
against 1.2% of right answers. The rule "flag anything ending in a full stop" gets
96.9% F1 without reading the evidence (98.7% precision, 95.1% recall).

**Limits:**
- The main results still contain this shortcut, so they must be read next to the
  version without it.
- Removing the full stop does not remove other style clues, such as writing a full
  sentence instead of a short label.

**Note on both decisions:** the full-stop, 3-word and record-count figures came from
the full data, before the split existed. From now on, rules and thresholds are
chosen without the test set.

## 5. Keep the current split (Phase 4, 2026-12-24)

**Decision:** keep the split as built. Do not move the groups of the six records inspected one by one into training.

**Whose call:** I wanted the change to be tried, and set the rule: keep
the current split if validation and test do not get closer. They did not.

| | Train | Validation | Test |
|---|---|---|---|
| **Current split (kept)** | | | |
| Records | 6,002 | 1,999 | 1,999 |
| Shared evidence | 22.7% | 29.9% | 11.0% |
| Right answer, average words | 2.23 | 2.16 | 2.26 |
| Hallucinated answer, average words | 10.92 | 11.10 | 11.08 |
| Evidence, average words | 55.4 | 56.2 | 54.9 |
| Similar-length records (same count) | 352 (176) | 116 (58) | 116 (58) |
| Damaged text (empty `""`) | 1.70% | 1.85% | 2.35% |
| **Six records' groups in train (tried)** | | | |
| Shared evidence | 22.7% | 29.9% | 11.0% |
| Damaged text | 1.72% | 1.80% | 2.35% |

In the version I tried, the other rows were the same to within 0.01 words. Test
was identical.

**Why it did not help:** the six groups hold only 8 records, so only 10 records
changed split. The gap comes from the 5,005 explored records barred from test. One
barred record bars its whole group, and bigger groups are more likely to contain
one, so test gets fewer records with shared evidence.

**Alternative measured, not adopted:** also choosing validation to have the same
shared-evidence rate as test. This gives 10.9% in validation and 11.0% in test,
leaves test unchanged, and keeps all the leakage rules. It changes 763 records,
raises training to 29.1%, and leaves 115 similar-length records in validation.
Damaged text in validation would be 1.60%, slightly further from test.

**Limits:** I have not measured whether the shared-evidence gap affects a
threshold. No model was run for this decision.

## 6. Matched validation tried, current split kept (Phase 4, 2026-12-24)

**Decision:** keep the current split. The matched version was measured in memory and
never saved.

**Whose call:** I wanted validation to be matched to test, and set the rule: go back to the current split if any other difference gets worse. One did.

**What was tried:** test stays the same. Validation is filled so that it has the same
number of records as test for each mix of length group, shared evidence and damaged
text. Any places left over go to records with neither shared evidence nor damaged
text. Damaged text was added because matching shared evidence alone moved it further
from test (1.60% against 2.35%). The groups of the six inspected records go into training.

| Gap between validation and test | Current split (kept) | Matched version |
|---|---|---|
| Shared evidence | 18.96 points | 0.00 points |
| Damaged text | 0.50 points | 0.00 points |
| Evidence, average words | 1.30 | 0.89 |
| Right answer, average words | 0.10 | 0.07 |
| **Hallucinated answer, average words** | **0.02** | **0.09 (worse)** |
| Similar-length records (same count) | 0 (0) | 0 (0) |

**Note:** the worse gap is 0.09 words on answers of about 11 words. That is
less than half its standard error (0.20 words), so it looks like chance. The rule had
no tolerance, so I did not add one after seeing the result.

**Still open:** whether to accept that small gap and use the matched
version. This should be settled before any model runs.

## 7. Use the matched validation set (Phase 4, 2026-12-24)

**Decision:** use the matched version from decision 6. It replaces the split kept in
decisions 5 and 6. The 0.09-word gap in hallucinated answer length is accepted.

**Whose call:** my choice.

| | Train | Validation | Test (unchanged) |
|---|---|---|---|
| Records | 6,002 | 1,999 | 1,999 |
| Shared evidence | 29.1% | 11.0% | 11.0% |
| Damaged text | 1.53% | 2.35% | 2.35% |
| Hallucinated answer, average words | 10.89 | 11.17 | 11.08 |
| Similar-length records (same count) | 352 (176) | 116 (58) | 116 (58) |

**Cost:** training now differs more from the other two, with more shared evidence and
less damaged text. All six records inspected one by one are in training.

**Checks:** all 22 pytest checks pass, including new ones for this matching.

## 8. How Phases 4 to 8 are run (2026-12-24)

**Decision:** the remaining phases are run without stopping and without quizzes. Choices that
I had not reviewed yet were marked **"to review"**. Decisions 9 to 16 were made during an
unattended run and accepted after the tests were finished. The final choices are committed before the test
set is used once, and nothing changes after it.

**Whose call:** mine.

## 9. How the baselines are built (Phase 5, 2026-12-24)

**Status:** accepted on 2026-12-25. Fixed before any baseline was run.

- **Length-only:** the score is the number of words. Nothing is trained.
- **Full-stop rule:** the score is 1 if the answer ends with a full stop. Added
  because Phase 4 showed that it is the strongest shortcut.
- **TF-IDF similarity:** the score is 1 minus the TF-IDF similarity of answer and
  evidence. It never sees labels.
- **TF-IDF classifier:** logistic regression on the answer's words and word pairs,
  plus three overlap numbers: similarity to the evidence, similarity to the
  question, and the share of answer words found in the evidence.
- **Why the evidence words are not used directly:** both answers of a record have the
  same evidence, so evidence words alone cannot separate them in a linear model.
  Only the overlap between answer and evidence can.
- **No tuning:** scikit-learn's default settings are used, except that one-letter words
  are kept, words must appear twice, and training may take more steps.
- **Second threshold view:** besides the 70% rule, I show the best F1 on validation.
  The 70% rule lets strong models accept many false alarms, which hides
  differences between them. The 70% rule remains the official one.
- **Uncertainty:** 1,000 bootstrap samples of whole evidence groups.

## 10. Add the not-copied rule as a baseline (Phase 5, 2026-12-24)

**Decision:** add a rule that flags an answer when it is not found word for word in
the evidence, ignoring case and punctuation.

**Status:** accepted on 2026-12-25. Added after seeing validation results.

**Why:** Phase 5 asks me to investigate when a model that should fail does well. On
validation, 94% of right answers are copied from the evidence, against 1% of
hallucinated ones (100% and 12% on similar-length records). Phase 4 missed this.

**Correction (2026-12-24):** I first wrote 96% here. That came from a quick check that also counted
an answer inside a longer word, such as "no" in "november". The rule only counts whole words:
1,880 of 1,999, or 94%. The rule and its results never used the 96%.

**What it means:** this rule does use the evidence, so it is not a pure shortcut. But
it only matches words, and would flag any correct answer that is reworded. NLI has to
beat it to show that understanding the evidence adds something on this data.

**I did not** filter or change the data because of it.

## 11. How the NLI tests are built (Phase 6, 2026-12-24)

**Status:** accepted on 2026-12-25. Fixed before any NLI score existed.

- **Model:** cross-encoder/nli-deberta-v3-xsmall, the smallest of the four candidates considered (284 MB, Apache 2.0 licence), so it fits a CPU. It is used as it is,
  without training on my data.
- **Score:** 1 minus the entailment probability, as planned in docs/experiments.md.
- **Input:** two versions are compared, answer alone and question followed by answer.
  The rule for choosing is in docs/experiments.md.
- **Too long:** if a pair passes 512 tokens, only the evidence is cut.
- **Wrong evidence:** each validation record gets the evidence of another validation
  record from a different evidence group, picked at random with seed 42. Both answers
  of a record get the same wrong evidence.
- **Sentence by sentence:** each evidence sentence is checked alone, and the best
  entailment is kept, as in SummaC-ZS. It uses the same input version as whole
  evidence. First on 300 random validation records (seed 42), then on all of
  validation if the timing allows.
- **MiniCheck is not run:** it is optional, and this phase is limited to downloading one small
  NLI model.

## 12. A subset where copying cannot help (Phase 6, 2026-12-24)

**Decision:** add one more validation subset, "equal copying". A record is in it when
**both** of its answers are copied from the evidence, or **neither** is. "Copied" means
the same as in decision 10: the answer appears word for word in the evidence, ignoring
case and punctuation. The original answers are used.

**Whose call:** mine. It was defined, counted and committed while the NLI run was
still going, before any NLI result was looked at. The results of the simple baselines
and of the answer-only model were already known.

| Validation records | Count | Worst-case 95% margin on recall |
|---|---|---|
| **Equal copying (all)** | **138** | about 8 points |
| - neither answer copied | 119 | about 9 points |
| - both answers copied | 19 | about 23 points |
| Only the right answer copied | 1,861 | not in the subset |
| Only the hallucinated answer copied | 0 | not in the subset |

**Too small?** Accepted on 2026-12-25, and fixed before counting: a group with a margin
above 10 points (fewer than 96 records) is too small, because I accepted about 9
points for similar length.
- The whole subset is large enough to report, with its uncertainty.
- "Both copied" is **too small**. I show its numbers but draw no conclusion.

**Warnings, written before any NLI result was seen:**
- 112 of the 138 records are yes/no questions. "Yes" and "no" are almost never in the
  evidence, so neither answer counts as copied. The subset mostly tests yes/no
  questions, not HaluEval in general.
- Length still helps here. The median right answer has 1 word and the median
  hallucinated answer has 9. A model can do well by spotting "yes" and "no".
- Only 14 records are both equal-copying and similar in length, which is too few to
  control both at once.
- So a model that does well here has not shown that it reads the evidence. The fair
  comparison is against length-only and answer-only on the same records.

**Use:** all models are compared on it on validation, with the thresholds already
chosen on full validation. Accepted on 2026-12-25: the same view is also shown in
the single test run, because it was fixed before that run. It is not used to choose
anything.

## 13. NLI reads the question and the answer (Phase 6, 2026-12-24)

**Decision:** NLI gets the question followed by the answer. The wrong-evidence test,
the sentence-by-sentence test and the final run use this input.

**Status:** accepted on 2026-12-25. It follows the rule written in
docs/experiments.md before any NLI score existed.

**Why:** AUROC on all validation records is 0.62, against 0.46 for the answer alone. The
difference is 0.17, with a 95% interval of 0.15 to 0.18.

**Also accepted on 2026-12-25:** sentence by sentence was run on all of validation,
because the 300-record sample took only 5 minutes. No model was tuned further after
these weak results.

## 14. Final model and test plan (Phase 8, 2026-12-24)

**Status:** accepted on 2026-12-25. Written and committed before the test run.

Accepted because it followed the rule fixed before the test. The 70% rule was a weak choice, and
version 2 replaced it.

**Final model:** the TF-IDF classifier, with a flag at a score of 0.0312 or more. It
follows decision 1: highest recall on validation with precision of at least 70%.

| Validation, all records | Precision | Recall | False alarms | Misses |
|---|---|---|---|---|
| **TF-IDF classifier (chosen)** | 0.71 | 0.994 | 830 | 12 |
| Not-copied rule | 0.94 | 0.990 | 119 | 19 |
| NLI, question and answer | 0.70 | 0.42 | 358 | 1,162 |

**What I pay for this:** 7 fewer misses than the not-copied rule, for 711 more false
alarms. The recall gap is real but tiny: 0.4 points, 95% interval 0.1 to 0.7. If false
alarms mattered more, the not-copied rule or the best-F1 threshold (precision 0.99,
recall 0.95) would be better. I did not change the rule after seeing this, because
changing a rule to fit the results is what the rule is there to prevent.

**Known before the test:** on similar-length validation records its precision is 0.64,
below the 70% minimum. It also relies partly on style clues.

**Test plan:**
- One run, `python -m src.final test`, with all nine models that are in the report. NLI
  with the answer alone is left out, because validation already ruled it out.
- Thresholds are read from the validation results and are not recomputed.
- All views from the earlier phases are reported, with 95% intervals.
- Paired comparisons are fixed now: TF-IDF classifier against NLI, the not-copied rule
  and answer-only; NLI against length-only; sentence by sentence against whole evidence.
- Nothing is changed after the run, whatever it shows.

## 15. The first test command stopped before using the test set (Phase 8, 2026-12-24)

**What happened:** the first `python -m src.final test` refused to start, because
a notes file (not part of this repo) was being written and was not committed. It stopped at its safety
check, before loading any test record. No score or result was produced.

**What I did:** committed that file and started the run again at 04:39, with the
same model, thresholds and code as in commit eb39a7d. That run was interrupted: see
decision 16.

**Status:** accepted on 2026-12-25.

## 16. The test run was interrupted and restarted (Phase 8, 2026-12-24)

**What happened:** the run started at 04:39. Windows shut down at 05:07, while the last
of the nine models, NLI sentence by sentence, was running. The scores of the other eight
were already saved. There is no reports/results/test.json and no test run in Trackio.

**Was a test score seen?** There is no sign of it in the saved files. The program prints and saves its
metrics only after all nine models have finished, and it never got that far.

**What I did:**
- Restarted with the model, thresholds and settings of commit eb39a7d.
- Reused the saved scores of NLI on the whole evidence, because they are complete: 3,998
  answers in the right order, with none missing. This was checked without computing any
  metric. Their runtime was not saved, so it is not reported.
- Ran the seven simple models again, because they take seconds. Their new scores match
  the saved ones.
- Ran NLI sentence by sentence from the start, because nothing had been saved.
- Changed src/final.py so that it can reuse complete NLI scores. The way answers are
  scored did not change.

**What it means:** the test answers were partly scored twice, but the results were
computed only once, and nothing was chosen or changed in between.

**Whose call:** the rule for an interrupted run is mine. The code change was accepted on 2026-12-25.
