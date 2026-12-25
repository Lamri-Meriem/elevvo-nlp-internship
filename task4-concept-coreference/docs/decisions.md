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
| 12 | Bonus, the search task: start from one mention. The **relevant papers** are the other papers of the topic that mention the same concept, or a concept below it. This follows the SciCo paper: a child concept implies its parent. A second, wider definition also counts the concepts above it. | Only the same concept; relevance judged by a person | Fixed before any score. The links to test are **predicted**, never the dataset's own, because the dataset's links also define what is relevant. |
| 13 | Bonus, the control: for the same number of papers opened, take the papers with the most similar mentions, without any link. | Compare only with "no links" | Opening more papers always finds more. The question is whether links choose them better than similarity does. |
| 14 | Bonus, two ways to predict links between clusters: a word rule (the parent's words are all inside the child's name) and a logistic regression trained on the training split. | A cross-encoder as in the SciCo paper | Cheap, and both run on a laptop. |
| 15 | A paper without an id gets the id at the end of its url (between one paper in five and one in six). If that is missing too, its title, and last a name of its own. | Use the empty id | Found after the first validation scores. The empty id made hundreds of papers look like one paper. It changes the bonus and the overlap figures, but not the pairwise scores, which do not use papers. |
| 16 | The model of epoch 3 is used, the best of three on validation. | A fixed number of epochs | Decided before the run. It uses validation a little more. |
| 17 | Idea 4 is not in the final system, although its F1 is higher (+0.014). | Keep it | The rule was written before: the interval must be above zero, and it is not. It is reported on test as a secondary system. |
| 18 | The features for predicting links use the general model as downloaded, not the trained one. | The trained model | The trained model has seen the training topics, so its similarities there would be too good to learn from. |
