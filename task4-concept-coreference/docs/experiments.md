# Experiments

The guesses were written before the scores they are about. All are Claude's, made during an unattended run. Two notes: guess 1 of
part A already used the 7% of identical texts counted on validation, and part C had no guess before its validation run.

## A. Which embedding, which input, which clustering (validation)

**Guesses, written before any validation score:**
1. **The exact string has high precision and very low recall.** Only 7% of the true pairs on validation have the same text.
2. **The general model beats SPECTER on mentions alone.** SPECTER is made for whole papers.
3. **Adding the sentence hurts.** It is about 30 words against 3, so two mentions of one concept in different
   sentences will look different. SciCo's authors saw a similar problem when they retrieved mentions.
4. **Average linkage beats connected components,** because one wrong link joins two whole groups.

**Result (validation, 100 topics, pairwise F1 over all pairs):**

| | Mention, average linkage | Mention, connected | With sentence, average linkage | With sentence, connected |
|---|---|---|---|---|
| General model | **0.637** | 0.589 | 0.482 | 0.392 |
| SPECTER | 0.596 | 0.555 | 0.412 | 0.351 |

Without a model: exact string 0.129, edit distance 0.509, word overlap 0.561, all in one cluster 0.247.

| Question | Gain in F1 |
|---|---|
| Average linkage instead of connected components (general, mention) | +0.048 [+0.020, +0.077] |
| General model instead of SPECTER (mention, average) | +0.041 [+0.011, +0.069] |
| Mention only instead of mention with sentence (general, average) | +0.155 [+0.110, +0.198] |
| General model instead of word overlap | +0.076 [+0.036, +0.123] |

**Conclusion:** the four guesses hold, and each question has the same answer in every setting tested
(`reports/results/validation_differences.json`).
- The sentence hurts in this simple form. This does not show that context is useless: the SciCo paper finds that whole
  paragraphs help a model that is trained and that reads both mentions together.
- Word overlap is a strong baseline, only 0.076 behind the best model as downloaded.
- The shuffled control fails as it should: precision 0.157, close to the 0.141 of random pairs.

## B. Improvement loop (validation)

**Errors read first.** 24 random examples of `general_mention_average`, spread over every kind of error
(`reports/results/errors_validation.json`). The causes below are Claude's reading and were not checked by hand.

| Cause | Example | Size on validation |
|---|---|---|
| A general concept is merged with a more specific one | "Object Detection problem" and "object detection in photographs" | 4,599 of 8,185 false merges are parent and child |
| Two sister concepts that differ by one word | "subgraph homomorphism" and "subgraph isomorphism finding" | 1,643 false merges have the same parent |
| Filler words change the vector | "matrix factorization scheme" and "matrix decompose" | not counted |
| Abbreviations | "NLI methods" and "Natural Language Inference recognition" | part of the 1,698 missed matches with no shared word |
| Broken text from the source | "Foroptimization problems", "non - parametric" | not counted |

**Plan, in this order.** An idea is kept only if the 95% interval of its F1 gain over the current best is above zero.

| # | Idea | Guess before the test | Why |
|---|---|---|---|
| 1 | Clean the mention before the embedding: remove filler words such as "problem" and "method", and join "non - parametric". The filler list is learned from the training split. (cheap) | +0.02 | Fixes missed matches, but does nothing about parent and child. |
| 2 | Train the general model on the SciCo training topics, so that a parent and its child are pushed apart. | +0.08 | It is the only idea that targets the biggest cause. SciCo's authors also gained most from training on this data. |
| 3 | Mix the cosine similarity with word overlap. | +0.01 | Words catch the sister concepts that differ by one word, but the model may already know this. |
| 4 | Replace abbreviations with their long form, when the topic's own text explains them. | +0.005 | Clear cases, but few. |

### Idea 1, cleaning: not kept
F1 0.637 to 0.636, a change of -0.001 [-0.022, +0.020]. Precision rises (0.595 to 0.620) and recall falls (0.686 to
0.652). The guess was wrong: the model already treats "problem" and "scheme" as unimportant, so removing them brings
nothing new. The filler list has 88 words and includes a few that do carry meaning, such as "estimation".

### Idea 2, training on SciCo: setup, written before the run
- One step reads up to 48 mentions of one training topic. The loss asks for a cosine above 0.5 for pairs of the same
  concept, and below 0.5 for all other pairs, parent and child included.
- 3 epochs, learning rate 0.00002, seed 42. No other setting is tried. After each epoch the model is scored on
  validation, and the best epoch is used.

**Result: kept.** F1 0.637 to 0.714, a gain of +0.077 [+0.049, +0.104]. The guess was +0.08.

| Epoch | Precision | Recall | F1 | F1, no shared word | F1, hardest 20% of topics |
|---|---|---|---|---|---|
| before | 0.595 | 0.686 | 0.637 | 0.245 | 0.534 |
| 1 | 0.674 | 0.729 | 0.700 | 0.232 | 0.656 |
| 2 | 0.678 | 0.747 | 0.711 | 0.366 | 0.669 |
| **3** | 0.709 | 0.719 | **0.714** | 0.357 | 0.682 |

Training took 92 minutes on the laptop. The epoch and the threshold were chosen on the same 100 topics, so this gain may
be slightly too high.

**Does it hold for papers not in training?** 26% of the validation mentions have a paper or a text that is also in the
training split, although no topic is shared. On the pairs without any of them (57% of the pairs), F1 goes from 0.675 to
0.717, a gain of +0.042 [+0.015, +0.070]. So the gain is real there too, but smaller. This was looked at after the choice
and changed nothing (`reports/results/validation_not_in_training.json`).

### Idea 3, mixing with word overlap: not kept
Best weight 0.9 for the model and 0.1 for the words: F1 0.711, a change of -0.003 [-0.022, +0.020]. Every weight from
0.1 to 0.9 is below the model alone. The trained model already uses the words.

### Idea 4, writing abbreviations in full: not kept
F1 0.727, a change of +0.014 [-0.015, +0.043]. The interval includes zero, so the rule says no.
- Looked at after the decision: on pairs with no shared word, F1 goes from 0.357 to 0.615, a gain of +0.258
  [+0.054, +0.436] (`reports/results/idea4_by_view.json`). Most of it comes from a few topics that are about one
  abbreviation, such as VQA or LSTM.
- It is also run on the test set, as a **secondary system declared before the test**. It cannot replace the final system.

**End of the loop:** 4 ideas tested, 1 kept, 2 failures in a row at the end. About 2 hours of computing.

## C. Bonus: do parent and child links help navigation? (validation)

**What counts as success, fixed before any score (decisions 12 to 14):** links must beat "open the same number of papers,
closest first", not only "no links". No guess was written for this part before its validation run.

**Predicting the links** (pairs of mentions, final clusters): the word rule reaches F1 0.208 (precision 0.372, recall
0.144). The trained logistic regression reaches 0.364 (precision 0.324, recall 0.416) and is used.

**The search task**, 100 topics, starting from every mention whose concept has something below it:

| Strategy | Relevant papers found | Papers opened | Share that is relevant |
|---|---|---|---|
| Same cluster | 0.370 | 8.8 | 0.900 |
| + children | 0.643 | 19.5 | 0.708 |
| + parents | 0.467 | 13.5 | 0.742 |
| + both | 0.737 | 24.1 | 0.657 |
| No links, as many papers as "+ children" | 0.647 | 19.5 | 0.713 |
| No links, as many papers as "+ both" | 0.745 | 24.1 | 0.663 |

**Conclusion:** child links find many more papers than the cluster alone (+0.272 [+0.224, +0.320]), but not more than
opening the same number of papers by similarity (-0.004 [-0.017, +0.008]).
- **Wider definition of relevant** (broader concepts count too): links are worse than similarity, -0.027 [-0.043, -0.014] for
  children and -0.019 [-0.033, -0.005] for both.
- **Links of the word rule:** they beat similarity by a very small margin, +0.007 [+0.002, +0.012] for children, but they find
  far fewer papers (0.464). The trained links were chosen because they predict links better (F1 0.364 against 0.208).

**Ceiling:** with the dataset's own clusters and links, child links beat similarity by +0.132 [+0.112, +0.154] at the same
cost. This is not a result, because those links also define what is relevant. It shows that better links could help.

## D. Test plan, frozen before the test

`reports/results/frozen.json` holds every choice. The test is run once with `python -m src.final test`.
- **Final system:** the general model trained on SciCo for 3 epochs, mention only, average linkage, threshold 0.60.
- **Main number:** pairwise F1 over all pairs. Main comparison: final system minus the general model as downloaded.
- **Also reported:** the baselines, the 8 embedding settings, idea 4 as a secondary system, and the bonus with trained
  links at probability 0.10.
- **Guess:** F1 of about 0.70, a little below validation. The gain over the general model stays above zero. Child links
  again do not beat similarity at the same cost.
- **Added after the first freeze commit, before the test run:** every score is also given for the pairs whose papers and
  texts are not in the training split. It is one more way to read the same clusters. No choice changed.
  Guess: the gain is still above zero there, but smaller.

## E. Test results (one run, after the freeze)

| Guess | Result |
|---|---|
| F1 of about 0.70 | **Too high.** 0.673 [0.634, 0.708] |
| The gain over the general model stays above zero | **Right.** +0.076 [+0.051, +0.102] |
| On papers and texts not in training, the gain is above zero but smaller | **Right.** +0.065 [+0.039, +0.090] |
| Child links do not beat similarity at the same cost | **Right.** +0.000 [-0.009, +0.010] |

- **Not confirmed:** the validation gains on the hardest 20% of topics (+0.028 [-0.027, +0.089] on test) and on pairs with no
  shared word (-0.025 [-0.058, +0.009] on test).
- **Idea 4**, the secondary system: +0.004 [-0.007, +0.016] on all pairs, +0.207 [+0.096, +0.315] on pairs with no shared word.
- **Wider definition in the bonus:** links are worse than similarity, -0.025 [-0.033, -0.017] for children and -0.019
  [-0.026, -0.012] for both.
- Nothing in the system was changed after this run.

## F. Corrections after the independent review

The review recomputed the scores from the saved clusters and found the same numbers. It found problems in the text, which were
corrected. The test was not run again. The two main ones:
- **CoNLL F1:** the 79.8 on test counts concepts with a single mention, and the SciCo paper does not. Without them, validation
  goes from 80.2 to 76.9 (`conll(..., singletons=False)`), and the review computed about 75.7 on test.
- **Bonus:** the results with the wider definition were saved but not written down.
