# Task 1 – Question Answering with Transformers

**Status:** ✅ Done, including both bonuses (model comparison, command-line tool and Streamlit app)

## 1. Goal

Given a passage and a question, find the answer inside the passage (extractive QA) with a pretrained transformer, and score it with Exact Match (EM) and F1 on SQuAD v1.1.

Everything is in one notebook, [`task1_qa_full.ipynb`](task1_qa_full.ipynb). The inference code lives in `qa_core.py`, shared by the notebook, `cli.py` and `app.py`.

## 2. Papers / references

- **Rajpurkar et al., SQuAD (2016).** *Draft, rewrite in your own words:* the dataset: questions written by crowdworkers on Wikipedia paragraphs, the answer is a span of the passage, and each validation question has several gold answers.
- **Devlin et al., BERT (2018).** *Draft:* the pretrained encoder these models build on. For QA a small head scores every token as a possible answer start and a possible answer end.
- **Sanh et al., DistilBERT (2019).** *Draft:* a smaller, faster BERT (6 layers) trained by distillation. It is the base model of this task.
- **Liu et al., RoBERTa (2019).** *Draft:* BERT's architecture with a better pre-training recipe. It was the best model in my comparison.
- **Karpathy, A Recipe for Training Neural Networks (2019).** *Draft:* my working loop: look at the data, build the evaluation and a dumb baseline first, run the model, compare with published numbers, doubt a result that does not match, then read the errors.

## 3. Data

- **Dataset:** SQuAD v1.1 from Hugging Face (`rajpurkar/squad`): **87,599** training and **10,570** validation questions. I evaluate on the validation set, where published scores come from.
- **Records:** `question`, `context`, and `answers` (answer text plus `answer_start`, a *character* position).
- **Validation set:** 2,067 distinct passages. Most questions have 3 gold answers (some have up to 6), and in **53.2%** of questions the annotators gave different strings. The metric takes the best match, which already limits how high EM can go.
- **Length:** question plus passage is 181.6 tokens on average (median 167, max 833). **217** examples (2.05%) exceed 384 tokens and **59** (0.56%) exceed 512, the limit of these models.

## 4. Baselines

Both predict a whole sentence of the passage. EM should be near zero, which tests that my scorer behaves.

| Baseline | EM | F1 |
|---|---|---|
| First sentence of the passage | 0.03 | 9.75 |
| Sentence sharing most words with the question | 0.23 | 19.02 |

## 5. Models

| Model | Checkpoint | Parameters |
|---|---|---|
| DistilBERT (cased) | `distilbert-base-cased-distilled-squad` | 65.2M |
| BERT-base (uncased) | `csarron/bert-base-uncased-squad-v1` | 108.9M |
| RoBERTa-base | `csarron/roberta-base-squad-v1` | 124.1M |

I used the checkpoints as published and did not fine-tune anything. I also tried ALBERT-base-v2, but it failed to load in my run, so it is skipped and the comparison has three models.

**Decoding.** Start and end scores are turned into an answer by searching valid spans (inside the passage, end ≥ start, at most 30 tokens), using sliding windows of 384 tokens with a stride of 128, and cutting the answer out of the original text with character offsets.

On a fixed sample of 3,000 validation questions with the same DistilBERT weights, decoding alone changed the score a lot:

| Decoder | EM | F1 |
|---|---|---|
| 1. Naive: independent argmax, text rebuilt from tokens | 70.23 | 79.71 |
| 2. Naive argmax, answer sliced from the original text | 78.40 | 85.54 |
| 3. Valid-span search, truncate at 512 | 78.93 | 86.50 |
| 4. Valid-span search + sliding windows | 79.07 | 86.62 |

Most of the gain came from step 2. The steps were applied in this order, so another order could split the effects a little differently.

## 6. Results

Full validation set, 10,570 questions. F1 intervals are 95% bootstrap intervals. Timing is seconds per 1,000 questions on one Colab GPU, and is only meaningful relative to the other rows.

| Model | EM | F1 | F1 95% CI | ΔF1 vs DistilBERT | s / 1k questions |
|---|---|---|---|---|---|
| **RoBERTa-base** | **82.92** | **90.14** | 89.62 – 90.60 | +3.11 [+2.57, +3.69] | 5.4 |
| BERT-base (uncased) | 80.92 | 88.24 | 87.70 – 88.74 | +1.22 [+0.68, +1.75] | 5.5 |
| DistilBERT (cased) | 79.62 | 87.02 | 86.46 – 87.57 | – | 3.5 |
| *Baseline: sentence sharing most words* | 0.23 | 19.02 | – | – | – |
| *Baseline: first sentence* | 0.03 | 9.75 | – | – | – |

**Reference points**
- **Published (DistilBERT model card):** EM 79.60 / F1 87.00. My DistilBERT run gives 79.62 / 87.02, so the pipeline reproduces the published score.
- **Human performance, SQuAD v1.1 test set:** EM 82.3 / F1 91.2 (SQuAD leaderboard). This is the test set, not the validation set I use, so it is only a rough comparison.
- **Oracle:** picking the best of the three models per question would reach F1 95.53, so the models fail on different questions. It is an upper bound that needs knowing which model is right.

**Sliding windows.** On the 59 validation examples longer than 512 tokens, EM goes from 57.63 (truncate at 512) to 71.19 (384-token windows), which is 10 questions fixed and 2 broken. Those questions are 0.56% of the validation set, so the effect on the full-set EM is about 0.08 points.

## 7. Error analysis

Done on RoBERTa-base, the best model.

**Where it fails.** 524 of 10,570 answers (5.0%) are complete misses (F1 = 0), which is 29% of all non-exact answers. The non-exact answers fall into these types:

| Type | Count | Share of non-exact |
|---|---|---|
| too long (contains the gold span) | 640 | 35.5% |
| wrong sentence | 379 | 21.0% |
| too short (inside the gold span) | 337 | 18.7% |
| right sentence, wrong span | 283 | 15.7% |
| shifted (partial overlap) | 166 | 9.2% |

**By question word.** *when* (EM 92.7) and *who* (89.4) are the easiest, *why* the hardest (EM 58.1, only 155 questions). Longer gold answers are harder: EM 89.9 for one-word answers against 62.3 for answers of more than 8 words.

**Examples of misses**

| Question | Prediction | Gold | Score |
|---|---|---|---|
| Which city is the most populous in California? | San Diego | Los Angeles | 6.1 |
| What Nobel Memorial Prize in Economic Sciences winner is also a university alumni member? | Thomas Sowell | Milton Friedman | 7.3 |
| …first Europeans to live in what modern New York borough? | Bushwick | Brooklyn | 11.5 |
| What does the ctenophora use to swim? | combs | cilia / "combs" – groups of cilia | 12.7 |
| What aspect of the economy did Genghis Khan exploit for intelligence gathering? | spy network | Yam route systems / … | -5.0 |

*My reading (a hypothesis, not measured):* the first two are the wrong entity of the right type, "combs" and "Bushwick" are arguable, and the vague *what aspect* questions are real failures. Twelve examples is a small sample, so these categories are impressions.

**Does the model know when it is wrong?** The score `start_logit + end_logit` carries information. Answering only the 80% most confident questions raises EM from 82.9 to 88.5, so low-confidence questions could be passed to a human.

## 8. Limits & caveats

- Checkpoints come from different authors with different fine-tuning recipes, so the comparison reflects the checkpoints, not only the architectures. ALBERT is skipped.
- Timings are from one GPU and include tokenisation and post-processing.
- The question-type breakdown uses a simple first-matching-word rule, and some groups are small.
- Error types are computed from character spans against the closest gold answer, a simplified idea of what the model meant.
- The confidence score is a raw logit sum, not a calibrated probability.
- SQuAD v1.1 always has an answer. These models return a span even when the passage has none (see the demo below).

## 9. What I learned

*Draft from the notebook, rewrite in your own words:*

- Look at the data first: a few lines measuring token lengths showed how much the 512-token limit matters.
- A baseline tests your evaluation code, not just something to beat.
- Compare with published numbers and doubt your own when they differ. My first score was about nine EM points under the model card.
- Decoding can matter as much as the model: slicing the answer from the original text instead of rebuilding it from tokens was worth +8.2 EM, with no error message anywhere.
- EM and F1 tell different stories: most imperfect answers have fuzzy boundaries, not total misses.
- Report uncertainty: bootstrap intervals show which model differences are real.

## 10. Next steps / bonus

**Bonuses done**
- **A, model comparison:** DistilBERT, BERT-base, RoBERTa-base (accuracy, size, speed).
- **B, interface:** a command-line tool and a Streamlit app.

**Not done yet**
- Fine-tune DistilBERT on the SQuAD training set myself, and see how close I get to the published checkpoint.
- Move to SQuAD 2.0 and learn when to answer "no answer", with a calibrated threshold.
- Look at ensembling, since the oracle line shows room for it.

## Run it

```bash
pip install -r requirements.txt

# command line
python cli.py -f demo_passage.txt -q "Who was the first person to step onto the Moon?" -m "RoBERTa-base" -k 3

# Streamlit app (needs qa_core.py in the same folder)
streamlit run app.py
```

### Demo

![Answerable question](demo/answerable.png)
![Unanswerable question](demo/unanswerable.png)

The model always returns a span, even when the passage has no answer. With RoBERTa-base the raw score drops from **13.4** on the answerable question to **-1.3** on the unanswerable one, but the "relative confidence" still shows 78%, because it only compares the candidates shown. The raw score is the better signal, and it is only comparable within one model.

## Reproducibility

Seed 42 · Decoding ablation sample: `val.shuffle(seed=42).select(range(3000))` · Model comparison on the full validation set (10,570 questions) · Summary tables in `results/` (`task1_summary.csv`, `task1_metrics.json`).
