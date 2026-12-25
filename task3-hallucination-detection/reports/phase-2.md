# Phase 2: Research

## What I did
Collected the idea, cost and limits of five papers. Full notes,
quotes, page references and what was not covered are in docs/papers.md.

## Why
To choose tests for a reason, and to know the weak points of my dataset before
looking at any score.

## The five papers
| Paper | Idea | What I take from it | Limit |
|---|---|---|---|
| 1. [HaluEval](https://arxiv.org/abs/2305.11747) (2023) | ChatGPT writes false but believable answers | My dataset, and reasons to check length and labels | Errors made on instruction; no human check described for QA |
| 2. [Annotation Artifacts](https://arxiv.org/abs/1803.02324) (2018) | Hide one text and see if the label can still be guessed | Answer-only model; inspired my wrong-evidence test | Human-written sentences, older models |
| 3. [SummaC](https://arxiv.org/abs/2111.09525) (2021) | Run NLI sentence by sentence, keep the best match | Sentence-by-sentence test | News summaries; may miss claims that need several sentences |
| 4. [MiniCheck](https://arxiv.org/abs/2404.10774) (2024) | Train a small checker on hard examples written by GPT-4 | Optional comparison; warning about HaluEval | Does not show which part is wrong; speed on my laptop not tested |
| 5. [Illusion of Progress](https://arxiv.org/abs/2508.08285) (2025) | Re-score detectors fairly and compare them with length | Length-only model as a serious baseline | Preprint; few models and datasets |

## How my question differs
- **Paper 5:** its detectors do not compare the answer with given evidence. They
  mostly use the model's own uncertainty or internal values. Mine asks whether
  given evidence supports the answer.
- **Papers 3 and 4:** these do use evidence, like this project. The difference is the text:
  they check summaries or longer generated claims, and I check short answers to
  questions.
- **So** none of their scores can be compared directly with mine.

## Length results from paper 5
AUROC with labels from an LLM judge. 0.5 means no skill.

| Setting | Method | Llama mean | Mistral mean |
|---|---|---|---|
| Few-shot (Table 6) | Length only | 0.671 | 0.693 |
| Few-shot (Table 6) | Semantic Entropy | 0.773 | 0.732 |
| Zero-shot (Table 9) | Length only | 0.643 | 0.644 |
| Zero-shot (Table 9) | Semantic Entropy | 0.760 | 0.712 |

- **What this shows:** length alone is better than no skill on their three datasets
  (NQ-Open, SQuAD, TriviaQA). It scores below Semantic Entropy on average.
- **What this does not show:** that length beats good detectors, or how well it works
  on HaluEval. The paper says hallucinated answers are longer in HaluEval too
  (Section 6.1, PDF page 7), but gives no detection score for it. The chart it refers to (Figure 6) could not be
  viewed.

## Tests to take into Phase 3
My three favourites. The final choice is made in Phase 3.
1. **Answer-only TF-IDF:** can the label be guessed without the evidence?
2. **Wrong-evidence test for NLI:** do scores change when the evidence is swapped?
   Right and hallucinated answers are reported separately.
3. **Sentence-by-sentence against whole-evidence NLI:** small sample first.

**Optional:** small MiniCheck (355M), only after the three above, on a small sample,
or on Kaggle if the laptop is too slow.

The hypotheses for tests 2 and 3 are in docs/experiments.md. None has been run.

## What I learned
- A good score can come from clues in the answer, without using the evidence.
- The size of the text given to an NLI model can matter as much as the model.
- HaluEval may contain a length clue and debatable labels. I check both in Phase 4.
- MiniCheck's authors left HaluEval out because its errors are "unnatural". They
  meant summaries. Applying this to QA is my own reasoning (docs/limitations.md).
