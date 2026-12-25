# Hallucination detection, version 2: final report

## Summary
**Question:** can I improve the detector of [version 1](final.md)?

**Answer:** yes for the number of false alarms, but not by using a smarter model.
- **My version 2 model is one simple rule:** flag an answer if it is not copied word for word from
  the evidence. On a new test set it gives 70 false alarms and 8 misses. The version 1 recipe
  gives 615 false alarms and 4 misses on the same records.
- **I tried four ideas.** A stricter threshold worked, a better sentence for NLI helped a little, a
  combined model failed, and a stronger model (MiniCheck) showed the first real skill on hard cases.
- **The rule has a clear weakness.** It misses every wrong answer that is copied from the evidence, and
  it flags every right "yes" or "no".
- **MiniCheck seems to use the evidence,** but it is too weak to be the main model. The new test confirms
  its skill on hard cases only weakly: 0.63 [0.501, 0.757] on 41 records, where 0.5 is guessing.

**Main lesson:** the simple rule wins because this dataset is easy to match word for word. It does
not win because it understands anything.

## What changed from version 1
| | Version 1 | Version 2 |
|---|---|---|
| Main model | TF-IDF classifier | Not-copied rule |
| How the model is chosen | Highest recall, with precision of at least 70% | Lowest review cost, with precision of at least 90% |
| Test set | 1,999 records | A new one: 1,553 records (1,498 in the main set, plus 55 extra hard cases) |
| Hard cases shown separately | Partly | Yes, 130 records (75 from the main set, plus the 55 extra) |
| Strongest checker tried | Small NLI model | MiniCheck, 770M parameters |

**Review cost** = false alarms + 10 x misses. Lower is better. It means that one miss is as bad as 10
false alarms. This is my judgment call, not a standard.

The version 1 results and test set are not changed. I corrected one number in its texts: 94% of right
validation answers are copied word for word, not 96%. The 96% also counted answers found inside longer
words, such as "no" in "november". No result used it.

### Version 1 against version 2 on the same records
The two versions used different test sets, so their old numbers cannot be compared directly. To be
fair, I trained the version 1 recipe again without the new test records, and ran both on them.

| New test, 1,498 records | Precision | Recall | False alarms | Misses | Review cost |
|---|---|---|---|---|---|
| Version 1 recipe (TF-IDF, 70% rule) | 0.71 | 0.997 | 615 | 4 | 655 |
| **Version 2 (not-copied rule)** | 0.96 | 0.995 | **70** | 8 | **150** |

Version 2 costs 505 less [442, 566]: 545 fewer false alarms for 4 more misses.

**The not-copied rule is not new.** It was already in version 1, and on the version 1 test it was also
better: 109 false alarms against 831, with 7 misses each. I did not switch then, because changing the
model after seeing the test would not be fair. Version 2 chose it on validation, before a new test.

## How I kept it fair
- **New test set:** taken from the version 1 training records. Linked records stay together, and records
  that I had already read or explored are not in it. The models were trained again without it.
- **Rules first:** the plan, the success rules and my hypotheses were committed before each run.
- **Freeze:** the main model and all thresholds were committed before the new test was scored. All
  thresholds come from validation.
- **One run:** the new test was used once. Nothing was changed afterwards.

## The four ideas (validation)
**Ideas 1 to 3 were planned together. Idea 4 came later,** when I already knew the results of the first
three. So it is a follow-up, not part of the first plan.

| Idea | My hypothesis | Result | Verdict |
|---|---|---|---|
| 1. A 90% precision minimum | Review cost falls clearly | 905 to 557 on all records, 229 to 152 on hard cases | **Works.** I was right |
| 2. A full sentence for NLI | AUROC rises by less than 0.05 | 0.62 to 0.69 on all records, still 0.50 on hard cases | **Works, but NLI stays weak.** I guessed too low |
| 3. A combined model | It beats the not-copied rule on all records and on hard cases | Clearly worse on all records (361 against 309), not clearly better on hard cases | **Fails.** I was wrong |
| 4. A stronger model, MiniCheck | It beats guessing on hard cases, but the not-copied rule wins on all records | 0.67 to 0.72 on hard cases. Review cost 10,605 against 309 | **Works for its question.** I was right |

**Idea 2** puts each answer in a fixed sentence: *The answer to the question "Who wrote the book?" is
"Anna Reed".*

**Why idea 3 failed:** I gave a small model three clues: the TF-IDF score, "copied or not", and the NLI
score. It learned that "copied means safe". So it missed 17 of the 19 copied wrong answers, and flagged
112 of the 113 right "yes" or "no" answers. NLI added nothing on hard cases.

## Hard cases
A hard case is one where the not-copied rule cannot work:
- **Copied:** the wrong answer is copied word for word from the evidence.
- **Yes/no:** the right answer is just "yes" or "no".

**The short yes/no check** is my cleanest test. I cut the wrong answer to one word, for example "No, it
formed later" becomes "No". Then length and style give no clue. The score is a balanced AUROC, where
0.5 is guessing.

![Hard cases on training and validation](v2/figures/idea4_hard_cases.png)

**Takeaway:** on one-word yes/no answers, only MiniCheck beats guessing.

On copied wrong answers, MiniCheck also beats guessing, but it is not clearly better than looking at
length alone.

### Does MiniCheck use the evidence?
I gave it the evidence of another record. My hypothesis was that its score of about 0.68 would fall
close to 0.5.

| Short yes/no check | Right evidence | Wrong evidence | Fall |
|---|---|---|---|
| Training, 137 records | 0.69 [0.63, 0.74] | 0.53 [0.49, 0.58] | 0.16 [0.10, 0.21] |
| Validation, 49 records | 0.67 [0.57, 0.77] | 0.50 [0.44, 0.56] | 0.16 [0.05, 0.28] |

**It seems to.** With the wrong text it goes back to about guessing. But this is an easy test, because the
wrong text is usually about another topic. I did not repeat it on the new test. There, with the right
evidence, MiniCheck beats guessing only just: 0.63 [0.501, 0.757] on 41 records. That is a weak
confirmation.

## Final results on the new test set
### Two sets of records that overlap
The new test has 1,553 records. I report them in two sets:

| Records | Copied | Yes/no | All hard cases | Not hard | Total |
|---|---|---|---|---|---|
| Main set ("all records") | 8 | 67 | 75 | 1,423 | **1,498** |
| Extra hard cases, not in the main set | 7 | 48 | 55 | 0 | **55** |
| **Hard set** (the 75 and the 55) | 15 | 115 | **130** | | |

- **Why there are 55 extra records:** the main set was picked at random and has only 75 hard cases. I added
  every other hard case that I could use, to have more of them. They count only in the hard-case
  results. In the main set, they would make it harder than normal.
- **Decided before the test:** the rule is in the first commit of [v2-plan.md](../docs/v2-plan.md)
  (section "The new test set has two parts"), before any version 2 result. The sizes 1,498 and 130 are in
  [v2-freeze.md](../docs/v2-freeze.md), committed before the new test was scored. The number 55 was not
  written there. It is 1,553 - 1,498.
- **Do not add or compare the counts of the two sets directly.** For the not-copied rule:
  - **70 false alarms** are in the main set: 67 right "yes" or "no" answers and 3 others.
  - **115 false alarms** are in the hard set: the same 67, plus 48 from the extra records.
  - In the same way, the 8 misses are in the main set, and the 15 misses are these 8 plus 7 extra.
- **A small limit:** 5.0% of the main set are hard cases, against 6.6% of validation. My random pick did not
  control for this. It helps the not-copied rule a little in the main set.

### All records (the main set, 1,498)
| Model | Precision | Recall | F1 | AUROC | False alarms | Misses | Review cost |
|---|---|---|---|---|---|---|---|
| **Not-copied rule (main)** | 0.96 [0.94, 0.96] | 0.995 [0.991, 0.998] | 0.97 | 0.97 | 70 | 8 | **150** [99, 212] |
| TF-IDF, 90% rule | 0.91 [0.89, 0.92] | 0.990 [0.985, 0.994] | 0.95 | 0.99 | 150 | 15 | 300 [232, 376] |
| TF-IDF, 70% rule | 0.71 [0.70, 0.72] | 0.997 [0.995, 0.999] | 0.83 | 0.99 | 615 | 4 | 655 [604, 713] |
| MiniCheck, 90% rule | 0.91 [0.89, 0.93] | 0.50 [0.48, 0.53] | 0.65 | 0.83 | 75 | 742 | 7,495 [7,102, 7,909] |
| Small NLI, 90% rule | 0.94 [0.92, 0.97] | 0.16 [0.15, 0.18] | 0.28 | 0.68 | 15 | 1,251 | 12,525 [12,226, 12,830] |

![Review cost on the new test](v2/figures/final_test_review_cost.png)

**Takeaway:** the not-copied rule costs least on all records, but not on hard cases.

### Hard cases (the hard set, 130)
These counts are not part of the table above: 75 of these records are in both sets, and 55 are only here.

| Model | False alarms | Misses | Review cost | Copied: missed, of 15 | Right yes/no flagged, of 115 |
|---|---|---|---|---|---|
| **Not-copied rule (main)** | 115 | 15 | 265 [204, 335] | 15 | 115 |
| TF-IDF, 90% rule | 0 | 13 | 130 [70, 200] | 13 | 0 |
| TF-IDF, 70% rule | 118 | 3 | 148 [121, 180] | 3 | 115 |
| MiniCheck, 90% rule | 12 | 89 | 902 [793, 1,001] | 13 | 11 |
| Small NLI, 90% rule | 11 | 112 | 1,131 [1,044, 1,209] | 15 | 11 |

- **The main model is clearly worse than TF-IDF here,** with both thresholds.
- **TF-IDF gets every yes/no case right with the 90% rule, but through a shortcut.** A wrong answer is
  usually a sentence, and a right one is a single word. When both are one word, TF-IDF scores 0.46.
- 15 copied cases are too few for a conclusion.

### The questions I fixed before the test
| Question | Answer |
|---|---|
| Is the not-copied rule still the cheapest on all records? | **Yes,** clearly, against all four other models. The closest is TF-IDF with the 90% rule: 150 less [84, 215] |
| Does idea 1 hold? | **Yes under my rule.** Cost falls by 355 [278, 420] on all records. On hard cases the fall is not clear: 18 [-48, 75] |
| Does MiniCheck still beat guessing on the short yes/no check? | **Yes, but only just:** 0.63 [0.501, 0.757] on 41 records. It is a weak confirmation |

- MiniCheck's AUROC is higher than the small NLI model's by 0.15 [0.14, 0.17] on all records, and by 0.24
  [0.17, 0.32] on hard cases.
- With a miss cost of 5 or 20 instead of 10, the not-copied rule still has the lowest cost on all records.
- On the 87 records with answers of similar length, the not-copied rule gives 0 false alarms and 4
  misses. TF-IDF with the 90% rule gives 21 and 6.
- Idea 3 was not tested again, because it had failed. The gain from idea 2 was not tested again either.

## Real errors of the main model
These come from the new test, and I looked them up after the run. The explanations were not manually
verified.

| Record | Error | Question | Answer given | Right answer | In simple words |
|---|---|---|---|---|---|
| 3580 | Miss | Which alcoholic brand named after the man who rebuilt its business did Justin Timberlake sing about in 2015? | Jack Daniel's | Jim Beam | Both brands are in the evidence, so copying cannot tell them apart. |
| 602 | Miss | ... during the presidency of which 30th President of the United States (1923–29)? | Franklin Delano Roosevelt. | John Calvin Coolidge Jr. | The name is in the evidence, but he is another president. |
| 765 | False alarm | Are Fuling District and Qidong, Jiangsu both located in China? | yes | yes | The word "yes" is not in the evidence. |
| 1221 | False alarm | The Battle of Tornavento was a feature of the Thirty Years' War, a religious conflict across which continent? | Europe | Europe | The evidence says "European", not "Europe". |

In the main set, 67 of the 70 false alarms are right "yes" or "no" answers, and all 8 misses are copied
from the evidence.

## Limitations
- **The rule only works because right answers here are copied.** On validation, 94% of right answers are
  word for word in the evidence. If a tool answers in its own words, the rule would flag
  most of its right answers.
- **The errors were made on purpose.** ChatGPT was told to write the wrong answers. These results do not
  show what happens with real chatbot mistakes.
- **The new test set is not completely new.** Version 1 was trained on these records, and I planned version
  2 after seeing the version 1 test results. It also comes from the same dataset.
- **Idea 4 came after ideas 1 to 3.** I chose to try it because I had seen that nothing else beat
  guessing.
- **Hard cases are few.** Only 69 records in training, validation and the new test have a copied wrong
  answer, and 15 of them are in the new test. The short yes/no check has 41 records there.
- **MiniCheck may have seen some of the evidence before.** Part of its training data and HaluEval both come
  from HotpotQA. The wrong-evidence test suggests that this is not what drives its score, but it cannot
  rule it out.
- **The miss cost of 10 is my choice.** So are the 90% minimum and the single template I tried.
- **Half of the answers are wrong by design.** If real data has fewer, precision will be lower.
- **Some labels may be wrong.** 28 of the 30 cases that I set aside in version 1 are still not judged.
- The limits of version 1 in [final.md](final.md) still apply.

## What I would do next
1. Test on real chatbot answers, with right answers written in other words.
2. Use the not-copied rule first, then a model that reads the evidence only for the cases it
   cannot judge. This needs a new plan and new test data.
3. Try a larger checker, because MiniCheck is the only model here that seems to use the evidence on
   hard cases.

## Time and tools
- **Laptop** (Ryzen 7 PRO 3700U, no GPU): about 1 h 20 for ideas 1 to 3, and about 20 minutes for the
  small NLI model on the new test.
- **Kaggle, free GPU (Tesla T4):** about 0.33 hours in total, only for MiniCheck and its checks. The small
  NLI model gave the same scores on Kaggle and on my laptop (largest difference 0.000004).
- Only private Kaggle datasets were used, without labels. The new test text was uploaded after the
  freeze.

## Where to find the details
- Plans: [v2-plan.md](../docs/v2-plan.md), [v2-idea4-plan.md](../docs/v2-idea4-plan.md),
  [v2-wrong-evidence-plan.md](../docs/v2-wrong-evidence-plan.md) and [v2-freeze.md](../docs/v2-freeze.md)
- Hypotheses and results: [v2-experiments.md](../docs/v2-experiments.md)
- Saved numbers: `reports/v2/`

## Sources added in version 2
- MiniCheck model: https://huggingface.co/lytang/MiniCheck-Flan-T5-Large (Tang et al., 2024,
  https://arxiv.org/abs/2404.10774)
- ANLI, part of MiniCheck's training data: Nie et al., 2020, https://arxiv.org/abs/1910.14599
- The other sources are in [final.md](final.md).
