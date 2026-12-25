# Experiments

Every guess was written before its run. All guesses are Claude's, made during an unattended run.

## A. Which embedding, which input, which clustering (validation)

**Guesses, written before any validation score:**
1. **The exact string has high precision and very low recall.** Only 7% of the true pairs on validation have the same text.
2. **The general model beats SPECTER on mentions alone.** SPECTER is made for whole papers.
3. **Adding the sentence hurts.** It is about 30 words against 3, so two mentions of one concept in different
   sentences will look different. SciCo's authors saw a similar problem when they retrieved mentions.
4. **Average linkage beats connected components,** because one wrong link joins two whole groups.
