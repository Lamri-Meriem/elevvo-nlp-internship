# Elevvo NLP Internship – Level 3

**Lamri Meriem** · Natural Language Processing Track · 1-month format (Nov 27 – Dec 27, 2026)
Internship by [Elevvo](https://elevvo.tech)

This repository contains my work on the Level 3 NLP tasks. Each task lives in its own folder with a notebook, a results folder, and a README covering the method, results, error analysis and limits.

## Completed tasks

| # | Task | Model(s) | Key metric(s) | Status |
|---|------|----------|---------------|--------|
| 1 | [Question Answering with Transformers](task1-question-answering/) | DistilBERT (SQuAD) | EM / F1 – _TBD_ | 🚧 In progress |
| 2 | [Text Summarization](task2-summarization/) | BART / T5 | ROUGE – _TBD_ | ⏳ Planned |
| 3 | [Hallucination Detection](task3-hallucination-detection/) | TF-IDF vs. cross-encoder | P / R / F1 – _TBD_ | ⏳ Planned |
| 5 | [Machine Translation Evaluation](task5-machine-translation/) | opus-mt-en-fr | BLEU / chrF – _TBD_ | ⏳ Planned |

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

## Reproducibility

Random seeds and sample IDs are saved in each task's `results/` folder.

## Author

GitHub: [Lamri-Meriem](https://github.com/Lamri-Meriem)
