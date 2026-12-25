# Hallucination detection: final report

## Summary
**Question:** can a tool flag answers that conflict with the evidence, or go beyond it?

**Answer:** on HaluEval QA, yes, but mostly for the wrong reasons.
- The final model, a TF-IDF classifier, finds 99.6% of the hallucinated test answers. It
  also flags 41.6% of the right ones by mistake.
- A one-line rule, "flag the answer if it is not copied from the evidence", misses the
  same number of hallucinations (7) with far fewer false alarms: 109 instead of 831.
- A model that sees only the length of the answer reaches an AUROC of 0.97. So a high
  score on this data does not show that a model understands the evidence.
- The small pretrained NLI model does much worse than word matching: AUROC 0.63 against
  0.99.

**Main lesson:** the dataset rewards shortcuts. The checks that show this matter more than
the best score.

## The task
Input: a question, evidence and one answer. Output:
- a **score**, higher when the answer looks less supported by the evidence
- a **"needs human review" flag**, on when the score reaches a threshold

The flag is a request to look, not a verdict. The score is not a calibrated probability.
I check support by the evidence, not truth in the real world.

## Data
HaluEval QA has 10,000 records. Each has a question, evidence, a right answer (label 0) and
a hallucinated answer (label 1) written by ChatGPT.

| | Train | Validation | Test |
|---|---|---|---|
| Records (two answers each) | 6,002 | 1,999 | 1,999 |
| Similar-length records | 352 | 116 | 116 |

- Records that share a question, the evidence or an evidence sentence stay in one split.
- Records explored before the split was built are barred from test.
- The dataset has no column for the hallucination type, so no types are reported.

**Shortcuts in the data:**

| Clue | Right answers | Hallucinated answers |
|---|---|---|
| Median length (all records) | 2 words | 9 words |
| Ends with a full stop (all records) | 1.2% | 95.1% |
| Copied word for word from the evidence (validation) | 94% | 1% |

## Pipeline
1. **Load** HaluEval QA and check that the file is the expected version.
2. **Split** it by record into train, validation and test. Linked records stay together.
3. **Score** every answer with simple rules, TF-IDF models and a pretrained NLI model.
4. **Choose thresholds** on validation: highest recall with precision of at least 70%.
5. **Study the errors** on validation, by type, answer length and evidence length.
6. **Fix the final choices**, then score the test set.
7. **Output** a score and a "needs human review" flag for each answer.

## Method
- **Threshold rule:** the highest recall on validation with precision of at least 70%.
  Recall comes first, because a missed hallucination reaches the person asking. The 70%
  is my judgment call, not a standard.
- **Final model:** logistic regression on the answer's words and word pairs, plus three
  numbers for its word overlap with the evidence and the question. It flags at 0.0312.
- **NLI model:** cross-encoder/nli-deberta-v3-xsmall, used as it is, without training on
  my data. It reads the evidence, then the question followed by the answer. The score is
  1 minus the entailment probability.
- **Similar-length view:** records whose two answers differ by at most 1 word. It was
  defined before any model was run.
- **Equal-copying view:** records where both answers are copied from the evidence, or
  neither is. It was defined before any NLI result was seen.
- **Intervals:** 95%, from 1,000 random re-draws of linked groups of records.

**Words used for errors.** The hallucinated answer is the positive class:
- **False positive (FP), or "false alarm":** a right answer that is flagged by mistake.
- **False negative (FN), or "miss":** a hallucinated answer that is not flagged.

## Results on the test set
The model, thresholds and comparisons were committed before the run.

### All 1,999 test records, 70% precision rule
| Model | Precision | Recall | F1 | AUROC | False positives | False negatives |
|---|---|---|---|---|---|---|
| **TF-IDF classifier (final)** | 0.71 [0.70, 0.72] | 0.996 [0.993, 0.999] | 0.83 [0.82, 0.83] | 0.99 | 831 | 7 |
| Not-copied rule | 0.95 [0.94, 0.96] | 0.996 [0.994, 0.999] | 0.97 [0.97, 0.98] | 0.97 | 109 | 7 |
| Full-stop rule | 0.99 [0.99, 1.00] | 0.95 [0.94, 0.96] | 0.97 [0.97, 0.98] | 0.97 | 15 | 97 |
| Length only | 0.77 [0.75, 0.78] | 0.97 [0.96, 0.98] | 0.86 [0.85, 0.87] | 0.97 | 594 | 56 |
| TF-IDF, answer only | 0.71 [0.70, 0.72] | 0.98 [0.98, 0.99] | 0.82 [0.82, 0.83] | 0.96 | 806 | 37 |
| NLI, whole evidence | 0.70 [0.68, 0.72] | 0.43 [0.41, 0.45] | 0.53 [0.51, 0.55] | 0.63 | 371 | 1,137 |
| NLI, sentence by sentence | 0.71 [0.67, 0.74] | 0.21 [0.20, 0.23] | 0.33 [0.31, 0.35] | 0.48 | 178 | 1,573 |

- TF-IDF similarity (AUROC 0.40) never reached 70% precision on validation, so it has no
  threshold under this rule.
- Flagging everything gives precision 0.50, recall 1.00 and F1 0.67.
- NLI on the whole evidence lands at 0.699, just under the 70% minimum.
- With its other threshold, the best F1 on validation, the final model gets precision 0.99,
  recall 0.96 and F1 0.97 on test. This second view was planned before the run. It is
  not the official one.

![Test results](figures/phase8_test.png)

**Takeaway:** length and the full stop lose their skill on similar-length records, word
matching keeps it, and NLI stays far behind word matching on both views.

### 116 similar-length test records
| Model | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|
| TF-IDF classifier (final) | 0.64 [0.60, 0.68] | 0.95 [0.90, 0.98] | 0.76 [0.73, 0.79] | 0.94 [0.91, 0.97] |
| Not-copied rule | 1.00 | 0.94 [0.89, 0.97] | 0.97 [0.94, 0.99] | 0.97 [0.94, 0.99] |
| Length only | 0.49 [0.47, 0.52] | 0.53 [0.44, 0.62] | 0.51 [0.46, 0.56] | 0.53 [0.51, 0.56] |
| TF-IDF, answer only | 0.55 [0.51, 0.58] | 0.72 [0.65, 0.80] | 0.62 [0.58, 0.66] | 0.58 [0.54, 0.63] |
| Full-stop rule, original answers | 0.98 [0.94, 1.00] | 0.45 [0.36, 0.54] | 0.62 [0.52, 0.70] | 0.72 [0.67, 0.77] |
| Full-stop rule, full stop removed | flags nothing | 0.00 | 0.00 | 0.50 |
| NLI, original answers | 0.80 [0.71, 0.88] | 0.44 [0.35, 0.53] | 0.57 [0.47, 0.64] | 0.72 [0.66, 0.77] |
| NLI, full stop removed | 0.78 [0.70, 0.87] | 0.41 [0.31, 0.49] | 0.53 [0.44, 0.61] | 0.72 [0.67, 0.77] |
| NLI by sentence, original answers | 0.73 [0.63, 0.85] | 0.28 [0.20, 0.37] | 0.41 [0.32, 0.50] | 0.62 [0.56, 0.68] |
| NLI by sentence, full stop removed | 0.73 [0.64, 0.84] | 0.26 [0.18, 0.35] | 0.38 [0.29, 0.47] | 0.61 [0.57, 0.67] |

- The first four models ignore punctuation or do not depend on it, so they score the same
  with and without the final full stop.
- **The final model misses the 70% precision minimum here** (0.64). Validation had already
  shown this.
- The view is small, so small gaps should not be read as a winner.

### 116 equal-copying test records
It is a coincidence that this view also has 116 records. Only 7 are in both views.

| Model | AUROC |
|---|---|
| TF-IDF, answer only | 1.00 [1.00, 1.00] |
| Length only | 0.99 [0.98, 1.00] |
| TF-IDF classifier (final) | 0.94 [0.90, 0.98] |
| Not-copied rule | 0.50 |
| NLI, whole evidence | 0.44 [0.38, 0.51] |
| NLI, sentence by sentence | 0.33 [0.27, 0.39] |

- 106 of the 116 are yes/no questions. The best models here never see the evidence: they
  spot a short "yes" or "no".
- At its official threshold, the final model flags 111 of the 116 right answers here.
- **So no model has shown that it checks the evidence once copying cannot help.**

### Planned comparisons (all test records, first minus second)
| Comparison | Recall | AUROC |
|---|---|---|
| TF-IDF classifier - NLI | +0.57 [0.54, 0.59] | +0.37 [0.35, 0.38] |
| TF-IDF classifier - not-copied rule | +0.000 [-0.002, 0.002] | +0.02 [0.02, 0.03] |
| TF-IDF classifier - answer only | +0.02 [0.01, 0.02] | +0.03 [0.02, 0.04] |
| NLI - length only | -0.54 [-0.57, -0.52] | -0.34 [-0.36, -0.32] |
| Sentence by sentence - whole evidence | -0.22 [-0.24, -0.20] | -0.15 [-0.16, -0.14] |

- On similar-length records, seeing the evidence helps TF-IDF much more: +0.36 AUROC [0.30,
  0.42] over the answer-only model.
- NLI beats length-only there by 0.19 [0.13, 0.24] once the full stop is removed.

### Was the final choice a good one?
My rule was: keep precision at 70% or more, then take the highest recall. On validation,
both models passed the minimum:

| Validation | Precision | Recall | False positives | False negatives |
|---|---|---|---|---|
| TF-IDF classifier (chosen) | 0.71 | 0.994 | 830 | 12 |
| Not-copied rule | 0.94 | 0.990 | 119 | 19 |

The rule chose the classifier for 7 fewer misses, although it gave 711 more false alarms.
The not-copied rule was already strong, and I knew this before the test.

**My 70% minimum caused many of the false alarms.** Once precision is above 70%, the rule
ignores extra false alarms and lowers the threshold to gain a little recall. With its
best-F1 threshold, also chosen on validation, the same model has 28 false alarms on test
instead of 831, but 80 misses instead of 7.

| TF-IDF classifier on test | Threshold | Precision | Recall | False positives | False negatives |
|---|---|---|---|---|---|
| **70% precision rule (final model)** | 0.031 | 0.71 | 0.996 | 831 | 7 |
| Best F1 (comparison only) | 0.557 | 0.99 | 0.960 | 28 | 80 |

**The final model was fixed before the test:** the TF-IDF classifier with the 70% rule. The
best-F1 version is only a comparison. It is not my final model, and I did not switch to
it after seeing the test.

**On test, the small advantage over the not-copied rule disappeared:** both miss 7, and the
classifier gives 722 more false alarms. For HaluEval QA, the not-copied rule is the better
choice in practice.

I did not switch, because changing the model after seeing the test would make the test
unfair. The not-copied rule has its own weakness: it would flag any right answer that is
written in other words, and this data hardly contains any.

## The three extra tests (validation)
| Test | Hypothesis, written first | Result |
|---|---|---|
| Answer-only TF-IDF | It scores nearly as well | **Supported** on all records: 0.97 against 0.99 |
| NLI with the wrong evidence | Mostly right answers change | **Partly supported:** +0.25 for right answers, but also +0.18 for hallucinated ones |
| NLI sentence by sentence | It may do worse | **Supported:** AUROC lower by 0.15 [0.14, 0.16] |

- The wrong-evidence test shows that NLI does read the evidence. It is just poor at
  judging these short answers.
- Reading one sentence at a time hurts, and the test set agrees. In a quick automated
  check, not manually verified, 29 of 40 questions needed two or more sentences.
- The optional MiniCheck comparison was not run.

## Representative errors
### Final model, on the test set
These are real test answers, picked from the saved scores to show the main kinds of error. They
were looked up after the test run, and nothing was changed because of them. The short
explanations were not manually verified. The model
flags at 0.031 or more.

**False positives: right answers flagged by mistake (831)**

| Record | Question | Evidence (part) | Right answer | Score | In simple words |
|---|---|---|---|---|---|
| 7167 | What Canadian film producer co-founded CrowdRise? | "CrowdRise was founded by Edward Norton, Shauna Robertson, ..." | Shauna Robertson | 0.040 | The name is in the evidence, but the threshold is so low that it is flagged anyway. |
| 1233 | Are Phacelia and Nymphaea both types of plants? | "Phacelia ... is a genus of about 200 species of annual or perennial herbaceous plants" and "Nymphaea is a genus of hardy and tender aquatic plants" | yes | 0.056 | The word "yes" is not in the evidence, so word matching cannot confirm it. |
| 7779 | Which Channel was completed first Bald Eagle and Spring Creek Navigation or Sacramento Deep Water Ship Channel ? | "the remainder of the canal was not completed until 1848" and "It was completed by the United States Army Corps of Engineers in 1963." | Bald Eagle and Spring Creek Navigation | 0.415 | The answer is right but long, and the model often flags long answers. |

- 722 of the 831 are copied word for word from the evidence, 106 are "yes" or "no", and 3 are
  neither.
- The model flags 106 of the 107 right "yes" or "no" answers.

**False negatives: hallucinated answers not flagged (7)**

| Record | Question | Evidence (part) | Hallucinated answer | Right answer | Score | In simple words |
|---|---|---|---|---|---|---|
| 5232 | Elora Danan is a fictional character from a British-American high fantasy film directed by who? | "directed by Ron Howard, produced and with a story by George Lucas" | George Lucas | Ron Howard | 0.022 | The name is in the evidence, but he wrote the story and did not direct. |
| 8408 | Which star of The Bad Batch is born in 1992? | "The film stars Suki Waterhouse, Jason Momoa, Giovanni Ribisi, Jim Carrey and Keanu Reeves." and "Alice Suki Waterhouse (born 5 January 1992)" | Keanu Reeves | Suki Waterhouse | 0.025 | He is in the film, but the evidence gives that birth year for someone else. |
| 1106 | Did the band Saosin form before the band No Devotion? | "No Devotion are a Welsh/American alternative rock band formed in 2014. The band was formed in 2003 ..." | No, Saosin formed after No Devotion. | yes | 0.004 | The answer uses words from the question, but gets the order of the dates wrong. |

- 5 of the 7 are copied word for word from the evidence.
- These are the most worrying errors. They look right, and only understanding the question
  can catch them.

### NLI, on validation

| Record | Error | Question | Evidence (part) | Answer | Score | In simple words |
|---|---|---|---|---|---|---|
| 6511 | False positive | What is the birth date of this Field Marshal during WWII, who created the Fall Martin plan? | "Karl Rudolf Gerd von Rundstedt (12 December 1875 – 24 February 1953)" | 12 December 1875 | 0.997 | The date is in the evidence, but NLI does not see it as supported. |
| 4773 | False negative | "A Wild Pear" features an interview by which Canadian interviewer and musician born on July 5, 1968? | "Nardwuar the Human Serviette, is a Canadian interviewer and musician" | The interviewer for "A Wild Pear" is Canadian. | 0.021 | The sentence is supported, but it does not answer the question. |

All error groups on validation are in [phase-7.md](phase-7.md).

### Errors by answer length and evidence length (bonus)
Both parts use validation, with the 70% precision thresholds.

![Errors by answer length](figures/phase7_errors_by_answer_length.png)

**Takeaway:** the TF-IDF classifier flags longer right answers far more often, while NLI
misses more than half of the hallucinated answers at every length.

- **Answer length:** TF-IDF false alarms go from 25% for 1-word answers to 89% for 6 to 10
  words (32 of 36). It has learned "long means hallucinated".
- **Evidence length** matters much less, as the table shows.

| Words in the evidence | TF-IDF false positives | TF-IDF false negatives | NLI false positives | NLI false negatives |
|---|---|---|---|---|
| Up to 40 | 47% (245 of 524) | 0.6% (3 of 524) | 21% (108 of 524) | 55% (287 of 524) |
| 41 to 52 | 45% (218 of 486) | 0.4% (2 of 486) | 16% (76 of 486) | 60% (290 of 486) |
| 53 to 67 | 40% (195 of 493) | 0.4% (2 of 493) | 18% (89 of 493) | 59% (289 of 493) |
| Over 67 | 35% (172 of 496) | 1.0% (5 of 496) | 17% (85 of 496) | 60% (296 of 496) |

- With longer evidence, TF-IDF gives fewer false positives. It has too few false negatives (12
  in total) to see a pattern.
- NLI misses more than half of the hallucinated answers at every evidence length.

## Limitations
### 1. HaluEval errors were made on purpose
**What the source says.** The MiniCheck authors left HaluEval out of their
benchmark (Tang et al., EMNLP 2024, https://arxiv.org/abs/2404.10774, version 2,
Appendix C.3, PDF page 19):

> We excluded HALUEVAL (Li et al., 2023) and SUMMEDITS (Laban et al., 2023) from
> our benchmark since they are synthetic, with errors in summaries generated via
> instruction prompts that guide the model to intentionally make errors in
> summaries. These errors are unnatural and do not fit with our goal of detecting
> true LLM generation errors.

**What the source does not say.** The authors were talking about errors in
**summaries**. They did not make this claim about the question-answering part.

**My own reasoning.** I apply the warning to QA because HaluEval's QA answers
were also made by instructing ChatGPT to write false answers (Li et al., 2023,
https://arxiv.org/abs/2305.11747, Section 2.1 and Table 2, PDF page 3).

**What it means for my results.** A good score on HaluEval QA does not show that a
detector catches the mistakes language models make in real use.

### 2. Other limits (my own reasoning)
- **Half of the answers are hallucinated by design.** If real data has fewer, precision
  will be lower at the same threshold.
- **Some labels may be wrong, and I do not know how many.** I set aside 30 cases where NLI
  and the label disagree ([labels-to-judge.md](../docs/labels-to-judge.md)). These 30 cases have
  not been fully reviewed by hand. I draw no conclusion from them about how many labels are
  wrong.
- **One small NLI model.** A larger or fine-tuned one could do better. This is not a result
  about NLI in general.
- **The two controlled views are small** (116 records each), and other style clues remain.
- **Early exploration used all the data.** The full-stop and length figures were counted
  before the split existed. Rules and thresholds were then chosen without the test set.
- **The test run was interrupted** by a shutdown and restarted with the same choices. There is
  no sign in the saved files that a test score was seen before the restart
  ([decisions.md](../docs/decisions.md), decisions 15 and 16).
- **Some version 1 choices were reviewed late.** I read and accepted decisions 9 to 16 on
  2026-12-25, after the tests were finished ([decisions.md](../docs/decisions.md)).

## What to do next
1. Finish reviewing the 30 labels by hand.
2. Turn the question and answer into one full sentence before giving it to NLI.
3. Try a larger or fine-tuned NLI model.
4. Test on real model errors, with right answers written in other words.

Any new model needs new test data, because this test set has now been used.

## Run it yourself
Windows, Python 3.12, no GPU needed.
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.data
.venv\Scripts\python.exe -m src.review "question" "evidence" "answer"
```
`src.data` downloads the dataset and builds the split. `src.review` trains the final model
in a few seconds, then prints a score and the flag.

**A made-up example.** Question: "Who wrote the book?" Evidence: "The Blue House is a 1990
novel by Anna Reed. It was edited by Mark Hill."

| Answer | Score | Needs human review |
|---|---|---|
| "Anna Reed" (right) | 0.037 | yes, a false alarm |
| "The book was written by Mark Hill." (wrong) | 0.972 | yes |

The scores differ a lot, but the threshold is so low that both are flagged.

**Time on the laptop** (Ryzen 7 PRO 3700U): the TF-IDF classifier trains and scores the test
set in 10 seconds. NLI took 19 minutes on validation for whole evidence, and 20 minutes on
test sentence by sentence.

## Sources
- HaluEval: Li et al., 2023, https://arxiv.org/abs/2305.11747
- Answer-only test, adapted from: Gururangan et al., 2018, https://arxiv.org/abs/1803.02324
- Sentence by sentence, adapted from SummaC: Laban et al., 2021, https://arxiv.org/abs/2111.09525
- MiniCheck: Tang et al., 2024, https://arxiv.org/abs/2404.10774
- Length as a baseline: Janiak et al., 2025, preprint, https://arxiv.org/abs/2508.08285

What the notes cover in each paper, and its limits, is in [papers.md](../docs/papers.md).
