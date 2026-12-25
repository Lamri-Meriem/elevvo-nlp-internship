# Version 2: final choices, frozen before the new test

**Status (2026-12-24): committed before the new test set is scored or uploaded.** After this,
nothing changes, whatever the test shows.

## Main model
**The not-copied rule:** flag an answer if it is not found word for word in the evidence. It has
the lowest review cost on validation (309), as the plan's rule asks.

## Compared with
All thresholds come from validation. They are saved in reports/v2/frozen.json.

| Model | Flags when the score is at least |
|---|---|
| Not-copied rule | 1 (not copied) |
| TF-IDF classifier, 70% rule | 0.0339 |
| TF-IDF classifier, 90% rule | 0.1414 |
| Small NLI with the template, 90% rule | 0.9993 |
| MiniCheck with the template, 90% rule | 0.9495 |

- The TF-IDF classifier is trained on the 4,445 training records only.
- The combined model (idea 3) and the version 1 NLI input are not tested again. Idea 3 failed on
  validation, and version 1's input was replaced by the template. So the new test says nothing new
  about idea 3, or about the gain from the template.

## What is reported, fixed now
- **All records:** the main part, 1,498 records picked to have the same mix as validation.
- **Hard cases:** all 130 (15 copied and 115 yes/no). Some are also in the main part.
- **Short yes/no check:** made from the 115 yes/no records, in the same way as before.
- **Similar length:** the records of the main part whose two answers differ by at most 1 word. All
  these models ignore the final full stop, so they score the same with and without it.
- Precision, recall, F1, AUROC, false alarms, misses and review cost with 10, and with 5 and 20
  for information. 95% intervals from 1,000 re-draws of linked groups.

**Planned comparisons:**

| Question | Answer is yes if |
|---|---|
| Is the not-copied rule still the cheapest? | its review cost on all records is clearly lower than each of the four others |
| Does idea 1 hold? | TF-IDF costs clearly less with the 90% rule than with 70% on all records, and not clearly more on hard cases |
| Does MiniCheck still beat guessing? | its balanced AUROC on the short yes/no check is clearly above 0.5 |

- The 15 copied cases are too few for a conclusion. Their numbers are shown only.
- The difference in AUROC between MiniCheck and the small NLI model is shown with its interval.

## How the run is done
1. Upload the evidence and claims of the new test set to a private Kaggle dataset, without labels,
   only to score MiniCheck. The small NLI model runs on my laptop.
2. Compute every metric once, with `python -m src.v2.final test`. The program refuses to run twice,
   or if anything is not committed.
3. If a run is interrupted, complete saved scores may be reused. No metric is computed before all
   scores are complete.

**Rehearsal:** the same program was run on validation first. It repeats every saved result.
