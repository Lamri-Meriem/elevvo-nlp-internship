# Runs

Two pretrained models were compared. Nothing was trained, and no setting was changed to get a better score.

| Step | Sentences | What for | Saved in |
|---|---|---|---|
| 1. Pilot | 200 | Write and correct the code and the checks | Not saved, never used as a result |
| 2. Freeze | – | Checks, views and settings fixed before opening the outputs | Commit `932c6b8` |
| 3. Main run | 3,000 | Both models, then the automatic reading of 100 sentences with the model names hidden, then the scores (once) | `translations.json`, `reading.json`, `metrics.json`, `checks.json` |
| 4. Explanation, after the scores | The same | Where the change between the models comes from, and the counts of quotation marks, language tags and lost characters | `explain.json` |
| 5. Extra run, after the scores | The same | The same models with simpler punctuation in the source | `normalized.json` |

Steps 4 and 5 explain the scores. They do not replace them.

**All runs:** Kaggle Tesla T4, beam size 4, at most 256 new tokens, batches of 32, 32-bit numbers.
