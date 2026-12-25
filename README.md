# Elevvo NLP Internship – Level 3

**Lamri Meriem** · Natural Language Processing Track ·
Internship by [Elevvo](https://elevvo.tech)

This repository contains my work on the Level 3 (advanced) NLP tasks. Each task lives in its own folder with a README covering the method, results, error analysis and limits. Task 1 is a notebook. Task 3 is a Python project (code in `src/`, tests in `tests/`, reports in `reports/`), not a notebook.

## Tasks

| # | Task | Model(s) | Key metric(s) | Status |
|---|------|----------|---------------|--------|
| 1 | [Question Answering with Transformers](task1-question-answering/) | DistilBERT, BERT-base, RoBERTa-base (SQuAD v1.1) | Best, RoBERTa-base: EM **82.92** / F1 **90.14** | ✅ Done |
| 2 | [Text Summarization](task2-summarization/) | bart-large-cnn, TextRank, distilbart fine-tuned on US bills | BART: ROUGE-1 **43.9** / ROUGE-2 **20.9** / ROUGE-Lsum **40.8** (first 3 sentences of the article: 39.8 / 17.2 / 36.2). ROUGE does not see wrong facts. | ✅ Done |
| 3 | [Hallucination Detection](task3-hallucination-detection/) | Not-copied rule, TF-IDF, NLI cross-encoder, MiniCheck | Best, not-copied rule: P **0.96** / R **0.995** / F1 **0.97** | ✅ Done |
| 4 | [Scientific Concept Coreference](task4-concept-coreference/) | all-mpnet-base-v2 trained on SciCo, SPECTER, exact string | Best, trained model: pairwise P **0.70** / R **0.64** / F1 **0.67** | ✅ Done |
| 5 | [Machine Translation Evaluation](task5-machine-translation/) | opus-mt-en-fr, opus-mt-tc-big-en-fr | Main model: BLEU **34.3**, chrF **60.9** (maybe too high: 63% of the sentences are in OPUS, the source of the training data) | ✅ Done |

I chose tasks 1, 2, 3, 4 and 5 of the Level 3 list.

**About the Task 2 result:** BART summarizes 3,000 news articles. It is better than copying the first 3 sentences, by 3.7 points of ROUGE-2, but 91% of its words are in pieces copied from the article. A small model fine-tuned on US bills goes from a ROUGE-2 of 13.2 to 33.2 on 1,000 bills. **Limit:** ROUGE does not see wrong facts. In an automatic reading, 6 of 40 news summaries had an error, and in 16 of the 3,000, BART gives an opinion to a writer that the article never names. No person has checked these readings yet. Task 2 is also a Python project, not a notebook. See the [Task 2 README](task2-summarization/) for the limits.

**About the Task 3 result:** the best model is a one-line rule that flags an answer if it is not copied word for word from the evidence. It wins because right answers in this dataset are mostly copied, not because it understands them, and it is clearly worse than TF-IDF on hard cases. On the same test, TF-IDF reaches F1 0.95, MiniCheck 0.65 and the small NLI cross-encoder 0.28. See the [Task 3 README](task3-hallucination-detection/) for the limits.

**About the Task 4 result:** the task is to group different names of the same scientific concept across papers. On the same test, the exact string reaches F1 0.12, shared words 0.53 and the general model without training 0.60. The final model is still weak when two names share no word (F1 0.16). Task 4 is also a Python project, not a notebook. See the [Task 4 README](task4-concept-coreference/) for the limits.

**About the Task 5 result:** two free models translate the same 2,887 sentences from Global Voices. The second model gets BLEU 34.7 and chrF 61.7, and is better by 2.4 BLEU points when both sides use the same quotes and apostrophes. But it cannot write `@`, `#` or letters such as `ã`. **Limit:** 1,893 of the 3,000 English sentences (63%) are also in OPUS, the source of the training data of both models, so the scores may be too high. The error labels were made automatically, and no person has checked them yet. See the [Task 5 README](task5-machine-translation/) and its [error report](task5-machine-translation/reports/error-report.md).

## Method used on every task

1. **Read first** – skim the key papers before writing code.
2. **Inspect the data** – real examples, length distributions, oddities.
3. **Evaluation skeleton + dumb baselines** – fixed seed, a metric I trust.
4. **Pretrained model** – compare against baselines and published numbers.
5. **Error analysis** – what fails, and why.
6. **Write-up** – results, limits, next steps.

Approach inspired by Andrej Karpathy's ["A Recipe for Training Neural Networks"](http://karpathy.github.io/2019/04/25/recipe/).

## Setup

```bash
pip install -r requirements.txt
```

Notebooks are written to run on Google Colab (free GPU).

Task 2 has its own pinned `requirements.txt`. The tests and charts run without a GPU. See [how to run it](task2-summarization/README.md#run-it).

Task 3 is separate: it has its own pinned `requirements.txt` and runs on a normal laptop with Python 3.12. Only the MiniCheck comparison was run on a free Kaggle GPU. See [how to run it](task3-hallucination-detection/README.md#run-it).

Task 4 is separate too, with its own pinned `requirements.txt`, and runs on a normal laptop without a GPU. See [how to run it](task4-concept-coreference/README.md#run-it).

Task 5 also has its own pinned `requirements.txt`. The tests and charts run without a GPU. See [how to run it](task5-machine-translation/README.md#run-it).

## Reproducibility

Random seeds and samples are given in each task's README. Saved results are in `results/` for Task 1, and in `reports/results/` and `reports/v2/` for Task 3. For Tasks 2, 4 and 5, they are in `reports/results/`.

## Author

GitHub: [Lamri-Meriem](https://github.com/Lamri-Meriem)
