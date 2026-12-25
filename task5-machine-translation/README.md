# Task 5 – Machine Translation Evaluation & Error Analysis

**Status:** ✅ Done, including the bonus (a second model on the same sentences)

This task is a Python project, not a notebook: the code is in `src/`, the tests in `tests/` and the results in `reports/`. The translations were made on a free Kaggle GPU.

**In short:** on 2,887 English sentences from Global Voices, opus-mt-en-fr reaches a BLEU of **34.3** and a chrF of **60.9**. A newer and bigger model looks equal with the default BLEU (+0.4), but it is 2.4 points better once both sides use the same quotes and apostrophes. Neither number shows the most regular error of the second model: it cannot write `@`, `#`, letters such as `ã` and `ñ`, or some French capitals such as `Ç`.

**The scores may be too high:** 1,893 of the 3,000 English sentences (63%) are also in OPUS, the source of the training data of both models.

The short error report is in [reports/error-report.md](reports/error-report.md).

## 1. Goal

Measure how well a free model translates news and blog text from English to French, find the errors that repeat, and show what the automatic scores miss.

## 2. Papers / references

- **[Prokopidis et al., Parallel Global Voices (2016)](https://aclanthology.org/L16-1144/):** the data. The sentence pairs were made by a program.
- **[Post, A Call for Clarity in Reporting BLEU Scores (2018)](https://aclanthology.org/W18-6319/):** SacreBLEU, and why the settings must be saved.
- **[Popović, chrF (2015)](https://aclanthology.org/W15-3049/):** a score on characters instead of words.
- **[Mathur et al., Tangled up in BLEU (2020)](https://arxiv.org/abs/2006.06264):** small BLEU differences often mean nothing for people.
- **[Tiedemann and Thottingal, OPUS-MT (2020)](https://aclanthology.org/2020.eamt-1.61/):** the project behind both models.

Notes on each paper are in [docs/papers.md](docs/papers.md).

## 3. Data

[Parallel Global Voices, English-French](https://huggingface.co/datasets/Nicolas-BZRD/Parallel_Global_Voices_English_French): 342,060 pairs in one Parquet file. The evaluation uses 3,000 random pairs, and 200 others, the pilot, served to write the code (seed 42). The row numbers are in [sample_ids.json](reports/results/sample_ids.json).

**What the checks found in the 342,060 pairs**

| Problem | Rows | Action |
|---|---|---|
| Exact duplicate pairs | 0 | – |
| English sentence already seen | 1,670 | Kept the first one only |
| French sentence already seen | 731 | Kept the first one only |
| Fewer than 5 English words (titles, labels) | 14,121 | Removed |
| More than 80 English words | 546 | Removed |
| English side in another language | 202 | Removed |
| French side in another language, often English that was never translated | 587 | Removed |
| Same text on both sides | 28 | Removed |

One row can have several problems. In total, 17,010 rows were removed before the sample was drawn.

**Badly aligned pairs.** In the sample, 113 of 3,000 pairs (3.8%) are not more similar in meaning than sentences that are only neighbours, measured with the LaBSE model. The main score leaves them out. The score with them is given too.

**The file was already filtered** by someone before me: no French text is shorter than 0.56 or longer than 1.67 times the English one.

## 4. Baselines

| Control, on the same 2,887 sentences | BLEU | chrF |
|---|---|---|
| Copy the English source | 3.8 | 27.3 |
| A French reference of another sentence (must fail) | 0.2 | 16.0 |

A chrF of 16 is what unrelated French text gets, so chrF does not start from zero.

## 5. Model(s)

| | Main model | Second model (bonus) |
|---|---|---|
| Name | [opus-mt-en-fr](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr) | [opus-mt-tc-big-en-fr](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-fr) |
| Released | February 2020 | March 2022 |
| Size | 512 numbers per token | 1,024 numbers per token |
| Training data | OPUS | OPUS, plus back-translated text |
| Time for 3,000 sentences on a T4 GPU | 93 s | 137 s |

Both have 6 layers on each side. Both use their default beam size (4). Nothing was trained or tuned.

## 6. Results

Corpus scores, with 95% intervals from 1,000 resamples of the sentences (500 in the explanations below).

| | Sentences | Main model | Second model | Difference |
|---|---|---|---|---|
| **BLEU** | 2,887 | **34.3** [33.5, 35.0] | 34.7 [34.0, 35.4] | +0.4 [-0.0, +0.8] |
| **chrF** | 2,887 | **60.9** [60.2, 61.4] | 61.7 [61.2, 62.2] | +0.9 [+0.5, +1.3] |
| BLEU, with the badly aligned pairs | 3,000 | 33.4 | 33.8 | +0.4 [+0.0, +0.8] |
| chrF, with the badly aligned pairs | 3,000 | 59.7 | 60.6 | +0.9 [+0.5, +1.2] |
| BLEU, one style of quotes and dashes | 2,887 | 34.7 | 37.1 | **+2.4** [+2.0, +2.8] |
| chrF, one style of quotes and dashes | 2,887 | 61.0 | 62.8 | **+1.8** [+1.5, +2.2] |

![Scores](reports/figures/scores.png)

*With default BLEU the two models look equal. chrF already prefers the second one, and one style of quotes makes the gap clear.*

**SacreBLEU signatures**
- BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- chrF: `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0` (beta 2, so it is chrF2)

**Reference points.** On the same news test (newsdiscusstest2015), the model cards give a BLEU of 40.0 for the main model and 40.3 for the second one. These are other texts, so they cannot be compared directly with the scores here.

### Why the scores change so little, or so much (bonus)

This part was made after the scores were seen. All numbers use one style of quotes and dashes on both sides, except the first point.

**What changes**
- **BLEU by default: almost nothing (+0.4).** The second model writes the curly apostrophe `’` in 769 sentences, and the references almost never do. BLEU counts these words as wrong. With one apostrophe, the difference is +1.8. With one style for all quotes, dashes and spaces, it is +2.4.
- **chrF: +0.9 by default, and +1.8 with one style.** An apostrophe is only one character, so chrF hides less of the difference.

**Where the difference comes from**

| Group of sentences | Sentences | BLEU, second minus main | chrF, second minus main |
|---|---|---|---|
| Source with `@`, `#` or a foreign letter such as `ã` | 174 | **-4.7** [-6.7, -2.8] | -0.8 [-1.7, +0.2] |
| All other sentences | 2,713 | **+2.9** [+2.5, +3.3] | +2.0 [+1.6, +2.4] |
| Without the 4 runaway outputs of the main model | 2,883 | +2.3 [+2.0, +2.7] | +1.6 [+1.4, +1.8] |

**About a third of the BLEU gain comes from the input** (a bit less for chrF)**.** The source text has curly quotes `“ ”`, which the main model does not know. Its model card lists a normalization step, but the Hugging Face version does not do it by default. In an extra run, the same sentences were translated again with simple punctuation, mainly simple quotes:

| Simple quotes in the source | Main model | Second model | Difference |
|---|---|---|---|
| BLEU | 35.5 (+0.7) | 37.1 (-0.1) | +1.6 [+1.2, +2.0] |
| chrF | 61.4 (+0.4) | 62.8 (-0.0) | +1.4 [+1.2, +1.6] |
| Sentences where all quotation marks are lost, of 252 | 10 instead of 195 | 11 instead of 8 | – |

**Which errors get better or worse with the second model**

| Error type | Main → second | Counted on | Sure? |
|---|---|---|---|
| **Better** | | | |
| Quotation marks lost | 195 → 8 | 252 sentences with a quotation | Yes |
| Meaning | 27 → 17 | 100 sentences, automatic reading | A hint (p = 0.013) |
| Runaway output | 4 → 0 | 2,887 sentences | Too few to be sure |
| Omission | 12 → 8 | 100 sentences, automatic reading | No |
| Word order | 4 → 1 | 100 sentences, automatic reading | No |
| **About the same** | | | |
| Terminology | 8 → 7 | 100 sentences, automatic reading | No |
| Grammar | 7 → 6 | 100 sentences, automatic reading | No |
| Negation | 1 → 0 | 100 sentences, automatic reading | Too few to be sure |
| **Worse** | | | |
| `@`, `#` or a foreign letter lost, automatic check | 0 → at least 157 | 203 sentences | Yes |
| Full count, with a wider definition | 2 → 175 | 2,887 sentences | Yes |
| French word broken at the start: "Être" → "tre", "Ça" → "a" | 0 → 5 | 2,887 sentences | Few, but the cause is known |
| Named entities | 7 → 14 | 100 sentences, automatic reading | No (p = 0.09) |

**Caution:** a part of the gain could be memory. See the limits.

## 7. Error analysis

Errors were counted in two ways, both automatic. The full tables and more examples are in the [error report](reports/error-report.md).

**1. An automatic reading of 100 random sentences**, both models, with the model names hidden. The labels were made during an unattended run. **No person has checked them yet.**

![Reading](reports/figures/reading.png)

*Errors of meaning are the most frequent. The second model has fewer of them, but more errors in names.*

| | Main model | Second model |
|---|---|---|
| Sentences with an error | 57 | 48 |
| Sentences with a serious error | 25 | 21 |
| Sentences with an error, without the missing language tags | 57 | 45 |

**Serious** means that the meaning is wrong or lost, or that a name is damaged. **Small** means that the reader still understands. If a dropped letter ("Medelln") counts as small, the second model has 16 serious errors instead of 21.

**Missing language tags.** The reading counts a missing tag such as `[es]` as a small error, but the human translators leave it out just as often. The labels were kept. Without them, the second model has 45 sentences with an error instead of 48 (p = 0.02 instead of 0.09). This was calculated after the results were known, so it is only a hint. The numbers for serious errors and named entities stay the same.

**2. Automatic checks on all 2,887 sentences**, also run on the human reference as a control.

![Checks](reports/figures/checks.png)

*The models lose fewer negations and use fewer unusual terms than the human translators seem to, because translators rewrite more. So a flag alone is not an error.*

**The errors that repeat**

| Pattern | Where it can happen | Main | Second | Human | Example |
|---|---|---|---|---|---|
| All quotation marks lost | 252 sentences | **195** | 8 | 19 | The reader no longer sees who is speaking |
| `@`, `#` or a foreign letter lost, automatic check | 203 sentences | 0 | **at least 157** | 2 | "Medellín" → "Medelln" |
| Full count, with a wider definition | 2,887 sentences | 2 | **175 (6.1%)** | 15 | "São Paulo" → "So Paulo" |
| Language tag changed into another language | 120 sentences | **14** | 1 | 0 | "[fr]" → "[en]" (main) |
| Whole sentence missing | 146 with two sentences or more | 5 | 9 | 15 flags, not read | "She believes little words will do." is gone (second) |
| Word-for-word translation | 100 sentences, automatic reading | **12** | 7 | – | "spread the word" → "répandre le mot" (main) |
| Wrong sense of a word | 100 sentences, automatic reading | **9** | 7 | – | "pool of photos" → "piscine de photos" (main) |

The human column does not add up (2 found by the check + 2 in the 18 missed sentences = 4, not 15) because the definitions differ: the check only counts a name that is still there but damaged ("Medelln"), while the full count also counts 11 sentences where the translators left the sign or name out, translated it, or used a plain spelling ("Chavez", "Bogota").

**Why two counts of lost characters?** The check was written before the evaluation translations were opened. The full count was made later, after a review. For the second model, the check missed 18 sentences: the plain spelling was elsewhere in the text ("Sao Jose"), the word did not look like a name, or the `@` or `#` word was also changed, translated or removed. In these 18 sentences, the main model and the human translators each lose a character in 2.

**Negation** errors are rare but dangerous. The main model turned "its never bad to prepare" into "c'est toujours mal de se préparer". The second one turned "Lawyers Back Candidates" into "les avocats ne peuvent pas soutenir les candidats".

**What BLEU and chrF miss**

![Metric limits](reports/figures/metric_limits.png)

*Sentences with a serious error can score as high as good ones.*

## 8. Limits & caveats

**The scores may be too high**
- **The models have probably seen many of these sentences.** 1,893 of the 3,000 English sentences are word for word in the OPUS copy of Global Voices, and 1,701 also have the same French. OPUS is the source of the training data of both models. The model cards do not list the exact texts, so this is not proved.
- **The second model may gain more from this.** With one typography, BLEU is higher on the sentences found in OPUS than on the others: by 0.9 points [-0.5, +2.5] for the main model and by 2.0 points [+0.6, +3.3] for the second one. So its gain is +2.8 on the sentences found in OPUS and +1.7 on the others. chrF does not show this. It is a weak sign, not a proof.
- This test is not perfect: the other sentences can be in the training data too, cut in a different way.

**The metrics**
- **One reference per sentence.** A good translation with other words loses points.
- **The references are not perfect.** Some add or drop a phrase, and 3.8% of the pairs were badly aligned. LaBSE can also miss a bad pair or refuse a good one.
- **LaBSE prefers literal translations,** so leaving out these pairs can help the models. With them, BLEU is 0.9 points lower.

**The error counts**
- **100 sentences is a small sample.** Between the two models, only the difference in meaning errors has a p-value below 0.05 (12 sentences against 2, p = 0.013). Ten differences were tested, so even this one is a hint and not a proof.
- **The model names were not fully hidden.** The style of quotes was made the same, but a missing `@`, a missing letter or missing quotation marks can show which model wrote the text.
- **The labels are not stable.** The flags were read twice, automatically, and a few verdicts changed. An independent review, also automatic, disagreed with a label in 4 of 20 sentences, and with 3 of about 40 flags. The 3 flags were corrected, the labels of the reading were not.
- **The automatic checks miss errors.** They only see what they were written for. For example, the check for missing sentences does not see most dialogues, and the check for lost characters missed 18 sentences.

**The set-up**
- **What was fixed before the scores, and what was not.** The commit history shows that the 14 automatic checks were fixed before the evaluation translations were opened (`932c6b8`). Their counts were saved in the same commit as the scores (`a24214d`), so the history does not show which came first. These parts came after the scores: "Why the scores change", the counts of lost quotation marks, language tags, broken words and runaway outputs, the reading of the flags, and the full count of lost characters.
- **The models were used as Hugging Face gives them.** The run with simple quotes shows that the main scores are a little unfair to the main model (0.7 BLEU with one typography). With other software, more errors may disappear.

**What the installation test covers**
- The steps of "Run it" were tested from a new copy with new packages, on the same computer: the tests, the charts, `src.errors`, `src.explain`, `src.vocabulary` and `src.normalized`. The saved results stayed the same.
- `src.data` was tested alone in a second new copy, because the first try was stopped when the computer had too little free memory. It gave exactly the same row numbers. It took about 5 minutes and 3.4 GB of memory. The data file was copied, not downloaded again.
- The translations on the GPU, and other systems than Windows 11, were not tested again.

**What was not checked by hand**
- The work was done during an unattended run. The choices are listed in [docs/decisions.md](docs/decisions.md) to be reviewed.
- No person has checked the error labels, the paper notes or the causes. 30 translations are ready to be judged.

## 9. What I learned

- **A small choice of characters can hide a real difference.** The apostrophe hides 1.4 BLEU points of the difference between the models. Apostrophes, quotes and dashes together hide 2.0.
- **Look at the vocabulary of a model first.** Two of the biggest errors come from characters that a model does not know.
- **An error check needs a control.** The second model drops the language tag in 63 of 120 sentences. This looked like an error, until the same count on the human translations gave 63 too.
- **The guess written before the run was wrong.** For the run with simple quotes, the notes expected a gain of 1 to 2 BLEU points for the main model. It was 0.7.

## 10. Next steps / bonus

**Bonus done:** the second model, compared in sections 6 and 7.

**Not done yet**
- Ask people who read both languages to judge a part of the translations, and compare their judgement with the scores.
- Repeat the test with articles published after both models were trained, so they cannot have seen them.
- Add a metric that compares meaning, such as COMET.
- Give the second model back the characters it cannot write, for example by protecting `@names` before translation.

## Run it

Made and tested on Windows 11 with Python 3.12, no GPU needed. This task has its own pinned `requirements.txt`. Run everything from this folder:

```
cd task5-machine-translation
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m src.charts
```

The tests check that the saved scores match the saved translations. `src.charts` draws the charts again from the saved results.

**Slower commands** (optional)

```
.venv\Scripts\python.exe -m src.data
.venv\Scripts\python.exe -m src.errors
.venv\Scripts\python.exe -m src.explain
.venv\Scripts\python.exe -m src.vocabulary
.venv\Scripts\python.exe -m src.normalized
```

- `src.data` downloads the dataset (58 MB), checks it, and confirms that the same sample comes out. After the download, it takes about 5 minutes and 3.4 GB of memory.
- The others count the errors and make the explanations again, and overwrite their files in `reports/results/`. Each takes about 2 minutes or less. `src.vocabulary` needs an internet connection.
- `python -m src.evaluate` refuses to run, because the scores are already saved.
- The translations need a GPU. `python -m src.kaggle_jobs build translate` writes the notebook that was used. It needs a file `kaggle_work/user.json` with your Kaggle name: `{"user": "..."}`.

**Files to look at**

| Path | What it holds |
|---|---|
| [`reports/error-report.md`](reports/error-report.md) | The short error report |
| [`reports/results/sample_ids.json`](reports/results/sample_ids.json) | The row numbers of the sample, and the seed |
| [`reports/results/metrics.json`](reports/results/metrics.json) | All scores, intervals and signatures |
| [`reports/results/translations.json`](reports/results/translations.json) | The 3,000 sentences with both translations |
| [`reports/results/reading.json`](reports/results/reading.json) | The automatic reading of 100 sentences, with each error |
| [`reports/results/checks.json`](reports/results/checks.json) | The automatic checks, with examples |
| [`reports/results/training_overlap.json`](reports/results/training_overlap.json) | How many sentences are in OPUS |
| [`docs/`](docs/) | Decisions and paper notes |

## Reproducibility

Seed 42 · Dataset and models pinned by revision in `config.yaml`, with a checksum for the data file · Kaggle: Tesla T4, PyTorch 2.11.0, Transformers 5.20.2 · Saved results in `reports/results/`. Another GPU can change a few words in the translations.

## Attribution and licence

The sentences come from **Parallel Global Voices (English-French)**, made by the NLP group of the [Institute for Language and Speech Processing](http://www.ilsp.gr/) for the European Language Resources Coordination, from the articles of [Global Voices](https://globalvoices.org) and its volunteer authors and translators. They are under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

**Changes made:** a sample was taken, and machine translations and error notes were added. The sentences quoted here and the files in `reports/results/` keep this attribution.

The code and reports are under the [MIT licence](LICENSE). opus-mt-en-fr is under Apache 2.0 and opus-mt-tc-big-en-fr under CC BY 4.0, both by the Language Technology Research Group at the University of Helsinki.
