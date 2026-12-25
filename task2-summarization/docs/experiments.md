# Runs

One pretrained model was compared with simple baselines on news, and one small model was fine-tuned on US bills. No setting was
searched, and there was no improvement loop (from the brief).

## Guesses, written before any score of the test sample

All were made during an unattended run. The first 3 sentences, TextRank and the oracle had already been scored on 300 validation
articles to try the code.

1. **BART and the first 3 sentences.** BART gets about 20.8 in ROUGE-2, as on its model card, and beats the first 3 sentences by
   3 to 4 points.
2. **TextRank** is about 4 points of ROUGE-2 below the first 3 sentences, because it does not know that news starts with the main facts.
3. **Cut articles.** Between 25% and 35% of the articles are longer than 1,024 tokens. BART is worse on them, but the first 3
   sentences are too, so most of the gap is not caused by the cut.
4. **Shorter inputs.** With 512 tokens, BART loses less than 1 point of ROUGE-2 on the long articles. With the most central sentences of the
   whole article, it does worse than with the start.
5. **Facts.** BART has fewer numbers and names that are not in the article than the human summaries, because it copies a lot.
6. **Fine-tuning on bills** adds more than 10 points of ROUGE-2, and more than half of the gain stays when the old model is forced to
   write long summaries.
