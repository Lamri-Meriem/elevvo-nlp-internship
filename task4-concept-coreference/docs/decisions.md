# Decisions

All of these were **chosen by Claude during an unattended run, to review**, except where the brief is named.

| # | Decision | Alternatives | Reason |
|---|---|---|---|
| 1 | Main metric: pairwise F1 over all pairs of all topics (from the brief). Also the average F1 per topic, and 95% intervals that resample topics. | CoNLL F1 | A system that links nothing gets 0 in pairwise F1, but a good part of the points in CoNLL F1. CoNLL F1 is reported only to compare with published scores. |
| 2 | Span ends are inclusive: the text is `tokens[start:end + 1]`. | Exclusive | Checked on real examples, and one-word mentions have `end == start`. There is a test for it. |
| 3 | In test topic 1034 (63 of 10,423 mentions) the flat offsets are wrong in the source file: they point one paragraph too far. They are corrected with the `mentions` field, which agrees with the flat offsets in all other topics. | Keep the wrong text, or drop the topic | The wrong text is not a concept at all ("collect terms with" instead of "text classification task"). Found and fixed before any score, without looking at the clusters. |
| 4 | Normalizing: lower case, punctuation becomes a space, single spaces. | Also remove plurals | Keeps "exact string" strict and easy to explain. |
| 5 | "Different wording" means that the normalized texts differ. A stricter view keeps only pairs with no shared word, small words such as "of" not counted. | Only one of the two | Few pairs have identical text, so the first view is nearly everything. The stricter one shows what word matching cannot do. |
| 6 | General model: all-mpnet-base-v2. Scientific model: SPECTER, in its Sentence-Transformers version. | all-MiniLM-L6-v2, SciBERT, SPECTER2 | Same size (12 layers, 768 numbers), so the training is what differs. SPECTER is the paper named in the brief. |
| 7 | Mention plus sentence is one text: "mention: sentence", or "mention [SEP] sentence" for SPECTER. | Averaging two vectors | The simplest form, close to how each model was trained. |
| 8 | The threshold is the one with the best pairwise F1 on validation, in steps of 0.01. The final system is the one with the best validation F1. | A precision minimum | Follows the main metric. |
| 9 | Pairs from the same paper are kept. | Remove them | The dataset annotates them, and there are few. |
| 10 | Kaggle is not used. | Free GPU | The laptop is fast enough for 26,000 short texts. |
| 11 | Extra baselines: edit distance (the baseline of the SciCo paper), word overlap, and a shuffled version of the exact clusters. | Only the three in the brief | The first two show what words alone can do. The last one must fail if the scoring is right. |
