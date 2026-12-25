# Elevvo NLP Internship – Level 3

**Lamri Meriem** · Natural Language Processing Track ·
Internship by [Elevvo](https://elevvo.tech)

This repository contains my work on the Level 3 (advanced) NLP tasks. Each task lives in its own folder with a README covering the method, results, error analysis and limits. Task 1 is a notebook. Task 3 is a Python project (code in `src/`, tests in `tests/`, reports in `reports/`), not a notebook.

## Tasks

| # | Task | Model(s) | Key metric(s) | Status |
|---|------|----------|---------------|--------|
| 1 | [Question Answering with Transformers](task1-question-answering/) | DistilBERT, BERT-base, RoBERTa-base (SQuAD v1.1) | Best, RoBERTa-base: EM **82.92** / F1 **90.14** | ✅ Done |
| 2 | [Text Summarization](task2-summarization/) | BART / T5 | ROUGE – _TBD_ | 🚧 Not started |
| 3 | [Hallucination Detection](task3-hallucination-detection/) | Not-copied rule, TF-IDF, NLI cross-encoder, MiniCheck | Best, not-copied rule: P **0.96** / R **0.995** / F1 **0.97** | ✅ Done |
| 5 | [Machine Translation Evaluation](task5-machine-translation/) | opus-mt-en-fr | BLEU / chrF – _TBD_ | 🚧 Not started |

**About the Task 3 result:** the best model is a one-line rule that flags an answer if it is not copied word for word from the evidence. It wins because right answers in this dataset are mostly copied, not because it understands them, and it is clearly worse than TF-IDF on hard cases. On the same test, TF-IDF reaches F1 0.95, MiniCheck 0.65 and the small NLI cross-encoder 0.28. See the [Task 3 README](task3-hallucination-detection/) for the limits.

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

Task 3 is separate: it has its own pinned `requirements.txt` and runs on a normal laptop with Python 3.12. Only the MiniCheck comparison was run on a free Kaggle GPU. See [how to run it](task3-hallucination-detection/README.md#run-it).

## Reproducibility

Random seeds and samples are given in each task's README. Saved results are in `results/` for Task 1, and in `reports/results/` and `reports/v2/` for Task 3.

## Author

GitHub: [Lamri-Meriem](https://github.com/Lamri-Meriem)
