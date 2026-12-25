# Experiments

Every guess was written before its run. All guesses are Claude's, made during an unattended run.

## A. Which embedding, which input, which clustering (validation)

**Guesses, written before any validation score:**
1. **The exact string has high precision and very low recall.** Only 7% of the true pairs on validation have the same text.
2. **The general model beats SPECTER on mentions alone.** SPECTER is made for whole papers.
3. **Adding the sentence hurts.** It is about 30 words against 3, so two mentions of one concept in different
   sentences will look different. SciCo's authors saw a similar problem when they retrieved mentions.
4. **Average linkage beats connected components,** because one wrong link joins two whole groups.

## B. Improvement loop (validation)

**Errors read first.** 32 random examples of `general_mention_average`, spread over every kind of error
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
