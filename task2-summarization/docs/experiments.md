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

## What came out

| # | Guess | Result | Right? |
|---|---|---|---|
| 1 | BART gets about 20.8 in ROUGE-2 and beats the first 3 sentences by 3 to 4 points | 20.85, and +3.65 [+3.25, +4.09] | Yes |
| 2 | TextRank is about 4 points below the first 3 sentences | 2.97 below [2.60, 3.35] | The order yes, the size no |
| 3 | 25% to 35% of the articles are cut. BART is worse on them, and so are the first 3 sentences | 30.1% cut. BART -4.11, first 3 sentences -3.80 | Yes |
| 4 | With 512 tokens, BART loses less than 1 point. The central sentences of the whole article do worse than the start | -0.16 [-0.64, +0.30], and -0.41 [-0.91, +0.08] | First part yes. Second part: the interval includes 0, so it is not shown |
| 5 | BART has fewer new numbers and names than the human summaries | 4.3% of the summaries against 29.3% | Yes |
| 6 | Fine-tuning adds more than 10 points of ROUGE-2, and more than half stays when the old model must write long summaries | +20.0 [+19.1, +21.0]. Against the old model with long summaries, 17.5 points stay | Yes |

All differences are in points of ROUGE-2.

## Runs

| Run | Where | Time |
|---|---|---|
| Samples, duplicates, lengths | Kaggle, no GPU | 10 minutes |
| BART on 3,000 articles | Kaggle T4 | 29 minutes |
| BART with other inputs, 3 times 904 articles | Kaggle T4 | 20 minutes |
| MiniCheck on three sets of summaries | Kaggle T4 | 28 minutes |
| Fine-tuning on 18,098 bills, 2 epochs, 4,526 steps | Kaggle T4 | 60 minutes |
| Summaries of 1,000 bills, 3 times | Kaggle T4 | 35 minutes |

The scoring of the bills was started twice. The first try was stopped by a time limit before it saved or showed anything.

The validation loss of the fine-tuned model went from 5.72 to 1.52 after epoch 1 and 1.46 after epoch 2. The last epoch was used, as decided before.

The check of summaries that look like training summaries ran later on Kaggle, without a GPU. All finished runs are also logged on this computer with Trackio
(`python -m src.tracking`).
