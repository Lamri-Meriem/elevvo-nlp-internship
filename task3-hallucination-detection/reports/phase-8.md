# Phase 8: Report

## What I did
Committed the final choices, ran the test set, then wrote [final.md](final.md) and finished
docs/study-guide.md.

## What happened with the test run
- The first command refused to start, because a file was not committed.
- The second was interrupted when Windows shut down at 05:07. Eight of nine models were
  saved, and no result had been computed.
- The third finished. It used the same model, thresholds and settings, and reused only the
  complete NLI scores. Details: docs/decisions.md, decisions 15 and 16.

## Results on test
| Model, all 1,999 records | Precision | Recall | False alarms | Misses |
|---|---|---|---|---|
| TF-IDF classifier (final) | 0.71 | 0.996 | 831 | 7 |
| Not-copied rule | 0.95 | 0.996 | 109 | 7 |
| NLI, whole evidence | 0.70 | 0.43 | 371 | 1,137 |

- On all records, test results are close to validation for every model.
- On similar-length records, the final model has precision 0.64, below my 70% minimum.

## What I learned
- The final model's small recall advantage on validation did not hold on test. The
  not-copied rule misses as few, with 722 fewer false alarms.
- I report this instead of switching models, because the test set can only be used once.
- Saving scores model by model made it possible to recover from the shutdown.
