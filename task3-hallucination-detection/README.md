# Task 3 – Detecting Hallucinated Responses

**Status:** ✅ Done, including the bonus (errors by answer length and evidence length)

This task is a Python project, not a notebook: the code is in `src/`, the tests in `tests/` and the results in `reports/`.

**Read more:** [version 2 report](reports/final-v2.md) (start here) · [version 1 report](reports/final.md) · [overview.html](reports/overview.html) (one page, works offline; GitHub shows its source, so download it and open it in a browser)

## 1. Goal

Given a question, some evidence and one answer, flag answers that conflict with the evidence or go beyond it. The output is a **score** and a **"needs human review" flag**. The flag is a request to look, not a verdict, and I check support by the evidence, not truth in the real world.

There are two versions. Version 1 compares simple rules, TF-IDF and a small pretrained NLI model. Version 2 tries to improve on it, with a new test set.

## 2. Papers / references

- **[Li et al., HaluEval (2023)](https://arxiv.org/abs/2305.11747):** the dataset. ChatGPT was told to write the false answers.
- **[Gururangan et al., Annotation Artifacts (2018)](https://arxiv.org/abs/1803.02324):** hide one text and see if the label can still be guessed. I adapted it into the answer-only test.
- **[Laban et al., SummaC (2021)](https://arxiv.org/abs/2111.09525):** run NLI sentence by sentence. I adapted it into the sentence-by-sentence test.
- **[Tang et al., MiniCheck (2024)](https://arxiv.org/abs/2404.10774):** the stronger checker of version 2, and a warning about HaluEval (see section 8).
- **[Janiak et al., The Illusion of Progress (2025, preprint)](https://arxiv.org/abs/2508.08285):** answer length as a serious baseline.

My notes on each paper are in [docs/papers.md](docs/papers.md).

## 3. Data

- **Dataset:** [HaluEval QA](https://huggingface.co/datasets/pminervini/HaluEval), 10,000 records → 20,000 labeled answers. Each record has a question, evidence, a right answer (label 0) and a hallucinated answer (label 1).
- **Version 1 split, by record:** 6,002 training, 1,999 validation and 1,999 test records. Records that share a question, the evidence or an evidence sentence stay in one split.
- **Version 2 test set:** 1,553 new records, taken from the version 1 training records. The models were trained again without them.

**Oddities found.** The data has strong shortcuts:

| Clue | Right answers | Hallucinated answers |
|---|---|---|
| Median length (all records) | 2 words | 9 words |
| Ends with a full stop (all records) | 1.2% | 95.1% |
| Copied word for word from the evidence (validation) | 94% | 1% |

## 4. Baselines

Version 1 test set, 1,999 records. Thresholds were chosen on validation: the highest recall with precision of at least 70%.

| Baseline | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|
| Flag everything | 0.50 | 1.00 | 0.67 | – |
| Length only | 0.77 | 0.97 | 0.86 | 0.97 |
| Full-stop rule | 0.99 | 0.95 | 0.97 | 0.97 |
| TF-IDF, answer only (never sees the evidence) | 0.71 | 0.98 | 0.82 | 0.96 |
| Not-copied rule: flag an answer that is not word for word in the evidence | 0.95 | 0.996 | 0.97 | 0.97 |

Length alone reaches an AUROC of 0.97, so a high score on this data does not show that a model understands the evidence.

## 5. Model(s)

| Model | What it is | Role |
|---|---|---|
| Not-copied rule | A one-line rule, no training | Version 2 main model |
| TF-IDF classifier | Logistic regression on words and word pairs, plus three word-overlap numbers | Version 1 final model |
| Small NLI | `cross-encoder/nli-deberta-v3-xsmall`, not trained on my data | Compared in both versions |
| MiniCheck | `lytang/MiniCheck-Flan-T5-Large`, 770M parameters, not trained on my data | Compared in version 2 |

**How the model is chosen**
- **Version 1:** highest recall, with precision of at least 70%.
- **Version 2:** lowest **review cost** (false alarms + 10 × misses), with precision of at least 90%.

## 6. Results

Intervals in brackets are 95%. A *false alarm* is a right answer that is flagged. A *miss* is a hallucinated answer that is not flagged. Each test set was used for one final set of results, with the model and thresholds fixed before.

### Version 2, new test set (main set, 1,498 records)

| Model | Precision | Recall | F1 | AUROC | False alarms | Misses | Review cost |
|---|---|---|---|---|---|---|---|
| **Not-copied rule (main)** | **0.96** [0.94, 0.96] | **0.995** [0.991, 0.998] | **0.97** | 0.97 | 70 | 8 | **150** [99, 212] |
| TF-IDF, 90% rule | 0.91 [0.89, 0.92] | 0.990 [0.985, 0.994] | 0.95 | 0.99 | 150 | 15 | 300 [232, 376] |
| TF-IDF, 70% rule (version 1 recipe) | 0.71 [0.70, 0.72] | 0.997 [0.995, 0.999] | 0.83 | 0.99 | 615 | 4 | 655 [604, 713] |
| MiniCheck, 90% rule | 0.91 [0.89, 0.93] | 0.50 [0.48, 0.53] | 0.65 | 0.83 | 75 | 742 | 7,495 [7,102, 7,909] |
| Small NLI, 90% rule | 0.94 [0.92, 0.97] | 0.16 [0.15, 0.18] | 0.28 | 0.68 | 15 | 1,251 | 12,525 [12,226, 12,830] |

![Review cost on the new test](reports/v2/figures/final_test_review_cost.png)

**The simplest rule wins because of the data, not because it understands anything.** On hard cases, where the wrong answer is copied or the right answer is just "yes" or "no", it is clearly worse than TF-IDF:

| Hard set, 130 records | False alarms | Misses | Review cost |
|---|---|---|---|
| Not-copied rule (main) | 115 | 15 | 265 [204, 335] |
| TF-IDF, 90% rule | 0 | 13 | 130 [70, 200] |
| TF-IDF, 70% rule | 118 | 3 | 148 [121, 180] |
| MiniCheck, 90% rule | 12 | 89 | 902 [793, 1,001] |
| Small NLI, 90% rule | 11 | 112 | 1,131 [1,044, 1,209] |

The two sets overlap (75 records are in both, 55 only in the hard set), so do not add or compare their counts directly.

**Does any model use the evidence?** On one-word yes/no answers, only MiniCheck beats guessing (0.5). With the evidence of another record, it falls from 0.67 to 0.50 on validation, so it seems to use the evidence. The new test confirms its skill only weakly: 0.63 [0.501, 0.757] on 41 records.

**The four ideas of version 2 (validation)**

| Idea | Result |
|---|---|
| 1. A 90% precision minimum | Works: review cost 905 to 557 |
| 2. A full sentence for NLI | Works, but NLI stays weak: AUROC 0.62 to 0.69, still 0.50 on hard cases |
| 3. A combined model | Fails: review cost 361, against 309 for the not-copied rule |
| 4. MiniCheck | Works for its question: 0.67 to 0.72 on hard cases, but review cost 10,605 against 309 |

### Version 1, test set (1,999 records)

| Model | Precision | Recall | F1 | AUROC | False alarms | Misses |
|---|---|---|---|---|---|---|
| **TF-IDF classifier (final)** | 0.71 [0.70, 0.72] | 0.996 [0.993, 0.999] | 0.83 [0.82, 0.83] | 0.99 | 831 | 7 |
| Not-copied rule | 0.95 [0.94, 0.96] | 0.996 [0.994, 0.999] | 0.97 [0.97, 0.98] | 0.97 | 109 | 7 |
| NLI, whole evidence | 0.70 [0.68, 0.72] | 0.43 [0.41, 0.45] | 0.53 [0.51, 0.55] | 0.63 | 371 | 1,137 |
| NLI, sentence by sentence | 0.71 [0.67, 0.74] | 0.21 [0.20, 0.23] | 0.33 [0.31, 0.35] | 0.48 | 178 | 1,573 |

The not-copied rule was already better here. I did not switch to it then, because changing the model after seeing the test would not be fair. Version 2 chose it on validation, before a new test.

**Reference points:** I have no published or human score that is directly comparable. The two versions used different test sets, so compare them only through the "version 1 recipe" row of the version 2 table.

## 7. Error analysis

**Version 2 main model, new test (main set).** 67 of the 70 false alarms are right "yes" or "no" answers. All 8 misses are copied from the evidence.

| Error | Question | Answer given | Right answer | Why |
|---|---|---|---|---|
| Miss | Which alcoholic brand named after the man who rebuilt its business did Justin Timberlake sing about in 2015? | Jack Daniel's | Jim Beam | Both brands are in the evidence, so copying cannot tell them apart. |
| False alarm | Are Fuling District and Qidong, Jiangsu both located in China? | yes | yes | The word "yes" is not in the evidence. |
| False alarm | The Battle of Tornavento was a feature of the Thirty Years' War, a religious conflict across which continent? | Europe | Europe | The evidence says "European", not "Europe". |

**Version 1 final model, test.** It flags 41.6% of the right answers. Of the 831 false alarms, 722 are copied word for word from the evidence, 106 are "yes" or "no", and 3 are neither. Of the 7 misses, 5 are copied from the evidence.

**By length (bonus, version 1 on validation)**
- **Answer length:** TF-IDF false alarms go from 25% for 1-word answers to 89% for 6 to 10 words (32 of 36). It has learned "long means hallucinated". NLI misses more than half of the hallucinated answers at every length.
- **Evidence length** matters much less. TF-IDF false alarms go from 47% (up to 40 words) to 35% (over 67 words).

![Errors by answer length](reports/figures/phase7_errors_by_answer_length.png)

The explanations of single errors were not manually verified. More examples are in both reports.

## 8. Limits & caveats

**The data (both versions)**
- **The errors were made on purpose.** ChatGPT was told to write the wrong answers. A good score here does not show that a detector catches real chatbot mistakes. The MiniCheck authors left HaluEval out of their benchmark for a similar reason. They were talking about summaries, and applying it to question answering is my own reasoning.
- **The data has shortcuts.** Right answers are short and copied, hallucinated ones are longer and end with a full stop.
- **Half of the answers are hallucinated by design.** If real data has fewer, precision will be lower.
- **Some labels may be wrong, and I do not know how many.** I set aside 30 cases to check, and 28 are still not judged.

**Version 2**
- **The rule only works because right answers here are copied** (94% on validation). If a tool answers in its own words, the rule would flag most of its right answers.
- **The new test set is not completely new.** Version 1 was trained on these records, I planned version 2 after seeing the version 1 test results, and it comes from the same dataset.
- **Idea 4 (MiniCheck) came after ideas 1 to 3.** I chose to try it because I had seen that nothing else beat guessing.
- **Hard cases are few.** Only 69 records in training, validation and the new test have a copied wrong answer, and 15 of them are in the new test. The short yes/no check has 41 records there.
- **The main set has slightly fewer hard cases than validation** (5.0% against 6.6%), which helps the not-copied rule a little.
- **MiniCheck may have seen some of the evidence before.** Part of its training data and HaluEval both come from HotpotQA. The wrong-evidence test suggests that this is not what drives its score, but cannot rule it out.
- **The wrong-evidence test is an easy one,** because the wrong text is usually about another topic. I did not repeat it on the new test.
- **Idea 3 and the gain from idea 2 were not tested again** on the new test.
- **The miss cost of 10 is my choice.** So are the 90% minimum and the single template I tried.

**Version 1**
- **The 70% precision minimum was my choice, and a weak one.** It caused many of the false alarms, and version 2 replaced it.
- **Precision falls to 0.64** on the 116 test records whose two answers have a similar length, below that minimum.
- **No version 1 model has shown that it checks the evidence once copying cannot help.**
- **The two controlled views are small** (116 records each), and other style clues remain.
- **Early exploration used all the data.** The full-stop and length figures were counted before the split existed. Rules and thresholds were then chosen without the test set.
- **The test run was interrupted** by a shutdown and restarted with the same choices. There is no sign in the saved files that a test score was seen before the restart ([docs/decisions.md](docs/decisions.md), decisions 15 and 16).
- **How many questions need two evidence sentences was not manually verified.** It comes from a quick automated check of 40 records ([docs/two-sentence-check.md](docs/two-sentence-check.md)).

**Models and choices (both versions)**
- **Only two pretrained checkers were tested,** a small NLI model and MiniCheck, without training them on this data. This is not a result about NLI in general.
- **The score is not a calibrated probability.**
- **Some version 1 choices were reviewed late.** I read and accepted decisions 9 to 16 on 2026-12-25, after the tests were finished ([docs/decisions.md](docs/decisions.md)).

## 9. What I learned

- A good score is not proof of understanding. Here the dataset rewards shortcuts, and the checks that show this matter more than the best score.
- A one-line rule can beat a trained classifier and pretrained models when the data is easy to match word for word.
- The rule for choosing a threshold matters. Once precision was above 70%, my version 1 rule ignored extra false alarms: 831 of them, against 28 with the best-F1 threshold (but 80 misses instead of 7).
- Report hard cases separately. The best model on all records is clearly worse than TF-IDF on hard cases.
- Giving a model the wrong evidence is a simple way to see whether it uses the evidence at all.
- Fix the choices before the test and use it once. This is why version 2 needed a new test set.

## 10. Next steps / bonus

**Bonus done**
- Errors by answer length and evidence length (section 7).

**Not done yet**
- Test on real chatbot answers, with right answers written in other words.
- Use the not-copied rule first, then a model that reads the evidence only for the cases it cannot judge. This needs a new plan and new test data.
- Try a larger or fine-tuned checker.
- Finish reviewing the 30 labels by hand.

## Run it

Made and tested on Windows 11 with Python 3.12, no GPU needed. This task has its own pinned `requirements.txt`. Run everything from this folder:

```
cd task3-hallucination-detection
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.data
.venv\Scripts\python.exe -m src.v2.data
```

The last two commands download the dataset, then build the splits of version 1 and version 2. The tests need both.

**Run the tests**

```
.venv\Scripts\python.exe -m pytest
```

Three tests are skipped in a fresh copy: two need saved scores that are not in git, and one needs the git history of the original project.

**Score one answer with the version 1 model** (trains it first, in a few seconds)

```
.venv\Scripts\python.exe -m src.review "Who wrote the book?" "The Blue House is a 1990 novel by Anna Reed. It was edited by Mark Hill." "Anna Reed"
```

It prints a score of 0.037 and `needs human review: yes`. The answer is right, so this is a false alarm. It shows the main weakness of version 1, a very low threshold. The version 2 rule would not flag it.

**Redo the validation experiments** (optional and slow)

```
.venv\Scripts\python.exe -m src.baselines flag_everything length_only full_stop_rule not_copied_rule tfidf_similarity tfidf_classifier tfidf_answer_only
.venv\Scripts\python.exe -m src.experiments inputs
.venv\Scripts\python.exe -m src.experiments wrong
.venv\Scripts\python.exe -m src.experiments sample
.venv\Scripts\python.exe -m src.experiments sentences
.venv\Scripts\python.exe -m src.v2.validate
```

- These commands overwrite the saved validation files in `reports/`, and `inputs` downloads the NLI model.
- `python -m src.errors` rebuilds the error counts. **It also replaces `docs/labels-to-judge.md`, so the verdicts in it would be lost.**
- MiniCheck ran on a free Kaggle GPU, with `src/v2/kaggle_idea4.py`.
- `python -m src.final test` and `python -m src.v2.final test` refuse to run, because both test sets have already been used.

## Folder guide

| Path | What it holds |
|---|---|
| [`reports/final-v2.md`](reports/final-v2.md), [`reports/final.md`](reports/final.md) | The two full reports |
| [`reports/overview.html`](reports/overview.html) | A simple one-page summary |
| `reports/phase-0.md` to `phase-8.md` | What was done and learned in each phase of version 1 |
| `reports/results/`, `reports/figures/`, `reports/v2/` | Saved metrics and charts |
| `docs/` | Plans, decisions, experiment logs, paper notes, glossary and study guide |
| `src/`, `src/v2/` | Code of version 1 and version 2 |
| `tests/` | Checks for leakage, labels, metrics and the final runs |
| `config.yaml`, `src/v2/config.yaml` | Settings of version 1 and version 2 |

`data/`, `models/` and `.trackio/` are created on your computer and are not in git.

## Reproducibility

Seed 42 · Dataset pinned by revision and checksum in `config.yaml` · The splits are rebuilt by `src.data` and `src.v2.data` · Saved metrics in `reports/results/` and `reports/v2/`.

The reports mention commits made before each test run. Those commits are in the original project's git history, which is not part of this repo.

## Licence

The code and reports of this task are under the [MIT licence](LICENSE). The HaluEval dataset, including the examples quoted here, the NLI model and MiniCheck belong to their authors and keep their own licences.
