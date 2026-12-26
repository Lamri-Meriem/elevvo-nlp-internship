# Task 2 – Text Summarization

**Status:** ✅ Done, including both bonuses (TextRank, and a small model fine-tuned on US bills)

This task is a Python project, not a notebook: the code is in `src/`, the tests in `tests/` and the results in `reports/`. The models ran on a free Kaggle GPU.

**In short:** on 3,000 news articles of the official test split, bart-large-cnn gets a ROUGE-2 of **20.9**. The first 3 sentences of the article already get **17.2**, so the real gain of the model is **3.7 points**. It is mostly a copier: 91% of its words are in pieces of 4 words or more copied from the article. BART was already trained on the training part of this dataset, so these scores say little about other texts.

**The biggest limit:** ROUGE does not see wrong facts. In an automatic reading of 40 summaries, 8 have an error: the first pass found 6, and a review found 2 more that it had missed. In 14 of the 3,000, BART gives an opinion to a wrong writer, compared with the human summary. *Automatic reading* means that a language model compared the text with its source. No person has checked it yet, and it can miss errors.

**Bonus 2:** a small model, fine-tuned for one hour on US bills, goes from a ROUGE-2 of 13.2 to **33.2**. It also makes a new kind of error: it moves the year of some laws by one.

## 1. Goal

Write short summaries of long news articles with a pretrained encoder-decoder model, compare them with simple baselines, and look for the errors that ROUGE does not show.

## 2. Papers / references

- **[See et al., Get To The Point (2017)](https://arxiv.org/abs/1704.04368):** the version of CNN/DailyMail used here, and the "first 3 sentences" baseline.
- **[Lewis et al., BART (2019)](https://arxiv.org/abs/1910.13461):** the main model.
- **[Lin, ROUGE (2004)](https://aclanthology.org/W04-1013/):** the metric.
- **[Mihalcea and Tarau, TextRank (2004)](https://aclanthology.org/W04-3252/):** the extractive method of bonus 1.
- **[Kornilova and Eidelman, BillSum (2019)](https://arxiv.org/abs/1910.00523):** the data of bonus 2.
- **[Kryściński et al., Neural Text Summarization: A Critical Evaluation (2019)](https://arxiv.org/abs/1908.08960):** what is wrong with this dataset and with ROUGE.
- **[Tang et al., MiniCheck (2024)](https://arxiv.org/abs/2404.10774):** the automatic fact check.
- **[Shleifer and Rush, Pre-trained Summarization Distillation (2020)](https://arxiv.org/abs/2010.13002):** the small model of bonus 2.

Notes on each paper are in [docs/papers.md](docs/papers.md).

## 3. Data

[CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail): news articles, each with a few short sentences ("highlights") written by the news site. They are called the human summary, or the reference, below.

| Split | Articles | Used for |
|---|---|---|
| Training | 287,113 | Only to look for duplicates. BART was already trained on it. |
| Validation | 13,368 | 300 articles to try the baselines (their IDs were not kept), 200 to try the model |
| Test | 11,490 | A random sample of **3,000** (seed 42) for all scores below |

The IDs of the sample are in [sample_ids.json](reports/results/sample_ids.json). In the test split, an article has 684 words on average and a human summary has 55 (words between spaces).

**What the checks found**

| Check | Test split (11,490) | Sample (3,000) |
|---|---|---|
| Same article in training | 0 | 0 |
| Same human summary in training | 6 | 3 |
| Near-duplicate of a training article | 44 | 8 |
| Article longer than the 1,024 tokens of BART | 3,333 (29.0%) | 904 (30.1%) |

- **Near-duplicate** means that at least half of the groups of 8 words of the test article are in one training article. News sites publish small updates of the same story.
- **Links in the human summaries:** 473 test summaries contain "READ" or "CLICK HERE", which is not a summary.
- **Training and test do not look the same:** 98,098 training articles start with a byline ("By ..."), but only 1 test article does.

**Cleaning:** only spaces and line breaks. In the bills of bonus 2, HTML codes and quotation marks were repaired too. Articles are cut after 1,024 tokens, the limit of the model.

## 4. Baselines

| System | What it does |
|---|---|
| **First 3 sentences** | Copies the start of the article. Strong for news, because the main facts come first. |
| TextRank (bonus 1) | Copies the 3 most central sentences: those that share the most words with the others |
| 3 random sentences | A floor for systems that copy |
| Oracle | Copies up to 3 sentences, chosen **with** the human summary. Not a real system: it shows how far copying can go. |
| Human summary of another article | Must fail. It shows what ROUGE gives for nothing. |

Gensim removed its summarizer in version 4, so TextRank is written here in `src/extractive.py`, with tests.

## 5. Model(s)

| | Main model | Bonus 2 |
|---|---|---|
| Name | [bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn) | [distilbart-cnn-6-6](https://huggingface.co/sshleifer/distilbart-cnn-6-6) |
| Already trained on | CNN/DailyMail, the same dataset | CNN/DailyMail |
| Trained for this task | No | Yes, on US bills |
| Input limit | 1,024 tokens | 1,024 tokens |

BART uses its own default settings: 4 beams, 56 to 142 tokens, no group of 3 words twice. It needed 29 minutes for the 3,000 summaries on a T4 GPU.

## 6. Results

### Main scores

F1 × 100 on 3,000 articles, with 95% intervals from 2,000 resamples of the articles.

| System | ROUGE-1 | ROUGE-2 | ROUGE-Lsum |
|---|---|---|---|
| **BART** | **43.9** [43.5, 44.4] | **20.9** [20.4, 21.3] | **40.8** [40.4, 41.3] |
| First 3 sentences | 39.8 [39.4, 40.2] | 17.2 [16.8, 17.6] | 36.2 [35.7, 36.6] |
| TextRank | 35.9 [35.5, 36.3] | 14.2 [13.9, 14.6] | 32.1 [31.8, 32.5] |
| 3 random sentences | 28.6 [28.2, 29.0] | 8.3 [8.0, 8.7] | 25.6 [25.3, 26.0] |
| Oracle | 56.9 [56.5, 57.3] | 33.5 [32.9, 34.0] | 52.7 [52.3, 53.2] |
| Human summary of another article | 12.5 [12.3, 12.7] | 0.6 [0.5, 0.7] | 11.6 [11.5, 11.8] |
| *BART minus first 3 sentences* | *+4.1 [+3.7, +4.6]* | *+3.7 [+3.2, +4.1]* | *+4.7 [+4.3, +5.1]* |

![Scores](reports/figures/scores.png)

*BART beats the first 3 sentences, but these beat TextRank. The oracle shows that copying the right sentences would score much higher.*

- **The average hides a lot.** BART has the better ROUGE-2 on 1,866 articles, the first 3 sentences on 1,111, and 23 are equal.
- **Near-duplicates change nothing.** Without the 8 articles, BART gets 20.8.
- **Settings:** `rouge-score` 0.1.2, Porter stemmer, one reference per article. For ROUGE-Lsum, each sentence is on its own line.

**Compared with published numbers** (not the same articles):

| Source | Split, as the source says it | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| BART, model card | "train" in its metadata | 42.95 | 20.81 | 40.04 (Lsum) |
| BART, paper | not named | 44.16 | 21.28 | 40.90 |
| First 3 sentences, See et al. | full test split | 40.34 | 17.70 | 36.57 |

The text of the model card does not say where its scores come from. Only its metadata has a split, "train", so they may not be test scores.

My ROUGE-1 (43.9 [43.5, 44.4]) is above the model card (42.95) and below the paper (44.16): the sample and the settings may differ, and the reason was not checked.

### Does cutting long articles hurt?

**Probably very little on this dataset,** but it was not possible to test BART with more than 1,024 tokens. 904 of the 3,000 articles (30.1%) were cut, and lost 25% of their tokens on average.

**1. BART is worse on cut articles, but so are the first 3 sentences.** So the gap comes mostly from the articles, not from the cut.

| ROUGE-2 | 2,096 articles that fit | 904 cut articles | Difference |
|---|---|---|---|
| BART | 22.1 | 18.0 | -4.1 [-5.1, -3.2] |
| First 3 sentences | 18.3 | 14.5 | -3.8 [-4.6, -3.0] |
| BART minus first 3 sentences | +3.8 | +3.4 | -0.3 [-1.2, +0.6] |

Articles just above and just below the limit (at most 200 tokens away) show the same: BART loses 2.8 points [-4.5, -1.2], and the first 3 sentences 2.2 [-3.6, -0.7].

**2. The same 904 articles with other inputs**

![Truncation](reports/figures/truncation.png)

*Even 512 tokens give almost the same score. With 256 tokens, BART loses 1.0 point. The central sentences of the whole article do not help.*

**3. What was lost.** Of the words of the human summaries that are in the article, only 3.8% are found in the lost part alone. This count includes common words such as "the". But for 199 of the 904 articles, the oracle picks at least one sentence from the lost part. So the cut can hurt single articles.

### Bonus 2: fine-tuning on US bills

**Data:** [BillSum](https://huggingface.co/datasets/FiscalNote/billsum), bills of the US Congress with summaries written by experts. The licence is CC0 (public domain). It is far from news: the summaries have 179 words on average, and 851 of the 1,000 test bills are longer than 1,024 tokens.

**Training:** distilbart-cnn-6-6 (230 million parameters), 18,098 bills, 2 epochs, 60 minutes on a T4 GPU. The last epoch is used, as decided before. No settings were searched.

**Leakage:** the same bill often comes back in a later Congress. So 551 training bills that look like one of the 1,000 test bills or 300 validation bills were removed.

Same 1,000 random test bills for all systems, with the same writing settings before and after:

| System | Words | ROUGE-1 | ROUGE-2 | ROUGE-Lsum |
|---|---|---|---|---|
| **After fine-tuning** | 175 | **53.4** [52.6, 54.3] | **33.2** [32.4, 34.1] | **47.7** [46.9, 48.6] |
| Before fine-tuning | 49 | 27.9 [27.2, 28.6] | 13.2 [12.7, 13.7] | 23.9 [23.4, 24.5] |
| Before, forced to write at least 200 tokens | 155 | 38.2 [37.6, 38.8] | 15.7 [15.3, 16.2] | 33.7 [33.1, 34.3] |
| First sentences, about 179 words | 135 | 37.4 [36.6, 38.1] | 17.2 [16.6, 17.7] | 32.2 [31.5, 32.9] |
| TextRank, about 179 words | 166 | 40.3 [39.6, 41.1] | 17.9 [17.2, 18.6] | 32.2 [31.4, 33.0] |
| First 3 sentences | 26 | 16.2 [15.6, 16.9] | 9.5 [9.0, 10.0] | 14.0 [13.4, 14.5] |
| Human summary of another bill | 179 | 22.8 [22.4, 23.3] | 3.3 [3.1, 3.4] | 19.0 [18.6, 19.4] |
| *After minus before* | | *+25.5 [+24.4, +26.7]* | *+20.0 [+19.1, +21.0]* | *+23.8 [+22.8, +24.8]* |

"About 179 words" means that sentences are added while they fit, and that there is always at least one. 179 is the average length of a training summary.

![Bonus 2](reports/figures/billsum.png)

*Fine-tuning helps much more than only writing longer summaries.*

- **It is not only length.** Before fine-tuning, the model writes short summaries, and this costs points. But simple baselines of about the same length only get 17.2 and 17.9. The old model, when forced to write more, gets 15.7. This last control is weak, because its text is often broken and repeats itself.
- **It learned the style of the experts:** "Amends the Internal Revenue Code to allow a tax credit to ...". It still copies a lot: 78% of its words are in copied pieces of 4 words or more, against 94% before and 60% for the experts.
- **It is probably not memory.** This was checked after the scores: 26 of the 1,000 human summaries have at least half of their groups of 8 words in one training summary. Without them, the gain is still 19.9 points.
- **Cut bills score lower.** After fine-tuning, ROUGE-2 is 31.8 on the 851 cut bills and 41.6 on the 149 that fit. The first sentences also lose (16.6 against 20.4), so the cut is not proved to be the cause.
- **A new error with years.** See section 7.

## 7. Error analysis

ROUGE counts shared words. It cannot see a wrong name or an invented fact, so this was checked in other ways. All of them are automatic, and **no person has checked them yet**.

### 1. An automatic reading of 40 random summaries

It was done against the full articles, before any score of the test sample was computed. The first pass found an error in 6 of 40. After the scores, an independent review, also automatic, found 2 more that the first pass had missed. So **at least 8 of 40 have an error** (20%, 95% interval 11% to 35%). Small and serious errors are counted together.

| Type | Summaries | Example |
|---|---|---|
| Invented fact | 3 | "Chelsea beat Arsenal 1-0". The article gives this score for an older match against Manchester United. |
| Unclear sentence | 2 | "last year" is lost, so an old final looks like a new one |
| Words given to the wrong person | 1 | "honoured" was said by the singer Foxes, not by Abbey Clancy |
| Wrong meaning or source | 2 | "police say", but it came from a news agency |

**The scores hardly help to find these errors.** The 8 summaries have a mean ROUGE-2 of 17.9 and the 32 others 23.0, but 8 is too few to be sure. One summary with a quote given to the wrong person gets 39.5. MiniCheck flags 3 of the 8, and 1 of the 32.

### 2. Automatic checks on all 3,000 summaries

The same checks also ran on the human summaries, to see how to read them.

![Facts](reports/figures/facts.png)

*BART adds far fewer new names and numbers than the human summaries. A flag is not always an error, as the last column of the table shows.*

| Check | BART | Human summaries | First 3 sentences (control) | Real errors among the BART flags that were read |
|---|---|---|---|---|
| Number not in the article | 9 | 239 | 0 | 4 of 9 |
| Name not in the article | 103 | 672 | 0 | 17 of 25 |
| Two names never side by side | 18 | 136 | 0 | 1 of 18 |
| Site notice such as "Click here" | 21 | 70 | 1 | 21 of 21 |

The last column only judges the flagged word. For example, one false alarm for a number is next to a real error, "6-4" for 6-3. One broken name, "Ge Melbourne Hospital", is counted in two rows. A site notice is always counted as an error, because it is not a summary. 20 of the 21 are not in the article, and 1 is copied from it. The flags of the human summaries were not read.

**The errors that repeat in BART**
- **A wrong writer.** Opinion articles of CNN often do not name their writer in the text. BART then adds one in 16 summaries: Julian Zelizer 6 times, Peter Bergen 3 times, 7 others once. The human summary names another writer in 14 of them, so these are wrong. In 1 it is the same writer (Zelizer), and in 1 it gives no name. A likely cause is that these names were frequent in the training summaries. This was not checked. The count was made after the scores.
- **Broken names.** "Kankakese" for Kankakee, "Bieniewski" for Bieniewicz, "Tor Pedo" for Torpedo, "Ge Melbourne Hospital" for Geelong Hospital.
- **Links instead of news.** "CLICK HERE for all the latest Liverpool news." The human summaries of the dataset have such links too, so the model can have learned them there.
- **Facts from outside the article.** "on Saturday", "last 16" or "3-0", when the article gives no day, no round and no score.
- **Wrong numbers are rare.** "£18.99" for £19.99, "$160,00" for $160,000.

### 3. MiniCheck, a small model that checks facts

| | Sentences | Not supported by the article |
|---|---|---|
| BART | 10,911 | 315 (2.9%) |
| Human summaries | 11,561 | 2,157 (18.7%) |
| BART summary of another article (control) | 10,911 | 10,833 (99.3%) |

It easily sees a summary of the wrong article, but it misses small errors, as the reading shows. In its paper, its balanced accuracy on CNN/DailyMail summaries is only 63.7% (50% is chance). So 2.9% is not the real error rate.

### 4. Copying

| | BART | Human summaries |
|---|---|---|
| Sentences copied word for word | 48.8% | 3.8% |
| Words inside a copied piece of 4 words or more | 90.9% | 35.5% |
| Summaries made only of copied sentences | 575 of 3,000 | 9 of 3,000 |

BART mainly picks sentences and shortens them. This can explain why it rarely changes a number, and also why a sentence can lose its context.

### 5. Numbers in the summaries of bills (bonus 2)

These counts were made after the scores. They are bills with at least one number that is not in the bill, of 1,000.

| Kind of number | Before | Before, forced to write more | After | Human summaries |
|---|---|---|---|---|
| Any | 37 | 301 | 92 | 101 |
| A year | 3 | 106 | 19 | 30 |
| Another number | 34 | 228 | 37 | 59 |
| Only the numbers of a list, such as "(7)" (not an error) | 0 | 7 | 36 | 21 |
| *Numbers not in the bill, per 1,000 words* | *1.0* | *4.6* | *0.8* | *0.9* |

One bill can have a new year and another new number, so the rows do not always add up to "Any".

**The count goes from 37 to 92 because the summaries are longer.** Per 1,000 words, the fine-tuned model has no more new numbers than before, and about as many as the experts.

But some of them are wrong. An automatic reading of 20 of the 92 bills found **9 real errors**. The other 11 only number a list. So all 9 flags that were not list numbers were real errors. 56 of the 92 flagged bills have such a number, so most of these may be real errors too. But 9 is a small sample, and the flags of the human summaries were not read. Two examples:
- **The year of a second title moves by one:** "PREP Act of 2017" for the PREP Act of 2016. This happens in 11 of the 1,000 bills, never in the human summaries, and only once in the texts of the old model (when it is forced to write more).
- **Wrong amounts:** "$12 million" for $12,000,000,000.

The check of names does not work on bills. It flags 91% of the new summaries and 86% of the human ones, because this style uses many capital letters.

## 8. Limits & caveats

**The data**
- **BART is at home here.** It was trained on the training part of this dataset. The scores say little about other news sites, other years or other kinds of text.
- **BART may have seen some test articles.** Its pretraining data has 160 GB of text with news in it, and the sites are not listed. This cannot be checked. The search for duplicates only covers the CNN/DailyMail training split.
- **Near-duplicates between training and test exist** (44 of 11,490). Shorter copied parts are more frequent: 563 test articles share at least 10% with one training article.
- **One human summary per article,** and some have links or facts from outside the article.
- **English news only,** from two sites.

**The metric**
- **ROUGE rewards the same words, not the same meaning,** and it does not see wrong facts.
- **Lengths differ.** BART writes 65 words on average, the first 3 sentences 78, TextRank 87 and the human summaries 52. Here, a lone "." is not counted as a word, so 52 is a bit less than the 55 of section 3. F1 partly corrects for this, but not fully.
- **The intervals only show the effect of the sample of articles.** They say nothing about the quality of the human summaries.

**The error counts**
- **40 summaries is a small sample.** It was read by a language model, very fast and in one pass. The review found 2 errors that this pass had missed, so there can be more. The flags of the checks were read in the same way.
- **The automatic checks miss errors.** They compare letters. A right name in the wrong place gets no flag. Only 25 of the 103 name flags were read.

**Bonus 2**
- **One training run, one seed.** Another run would give a slightly different score.
- **The gain is for US bills only.** The fine-tuned model was not tested on news again, so it may be worse there now.
- **The model reads the start of a bill only.** 851 of the 1,000 test bills were cut. They score lower than the others, but it was not tested if the cut is the reason.
- **1,895 of the 18,949 summaries of the official training split are longer than the 400 tokens** that the model learned to write, so their end was cut. 53 of the 1,000 new summaries stopped at this limit.
- **The model is not published.** It is only saved in the output of the private Kaggle notebook.

**What was fixed before the scores, and what was not.** The commit history shows that the settings, the sample, the checks and the guesses were saved before the test sample was scored, and that the first reading was saved before the scores too. These parts came after the scores: the 2 corrections of the reading, the count of wrong writers, the scores of the 40 summaries that were read, and for bonus 2 the check of memory and the count and reading of numbers.

**What the installation test covers**
- The steps of "Run it" were tested from a new copy with new packages, on the same computer: the tests, the charts, and the notebook writer. The charts are identical, the saved results did not change, and the two final evaluations refuse to run again.
- The installation needed several tries, because the internet connection was lost. It downloads many packages.
- Not tested in the new copy: `src.data`, and the scripts that need the summaries of the notebooks. The models were not run again, and other systems than Windows 11 were not tried.

**What was not checked by hand**
- The work was done during an unattended run. The choices are listed in [docs/decisions.md](docs/decisions.md) to be reviewed.
- No person has checked the readings, the paper notes or the causes. 20 summaries are ready to be judged.

## 9. What I learned

- **A score needs a simple baseline next to it.** 20.9 looks good alone. Next to 17.2 for the first 3 sentences, the gain is much smaller.
- **On news, the start is almost enough.** Half of the input gives nearly the same score.
- **A good summarizer can be mostly a copier.** That keeps the facts right most of the time, but not the context.
- **Human summaries are not a perfect control.** They have more flags than BART, perhaps because people add facts from outside the article. These flags were not read.
- **Fine-tuning on the right kind of text changes a lot,** more than any baseline with the same length. But a higher ROUGE does not mean that every fact is right: a new error with years came with it.
- **One automatic reading is not enough.** The second look found errors that the first one had missed.
- **Two of the six guesses written before the scores were partly wrong.** They are in [docs/experiments.md](docs/experiments.md).

## 10. Next steps / bonus

**Bonus done:** TextRank (section 6), and a small model fine-tuned on US bills (section 6).

**Not done yet**
- Ask people to judge a part of the summaries, and compare with the scores.
- Test BART on newer articles from other sites.
- Remove or hide the names that are not in the article, and see what is lost.
- For bills, try a model that reads more than 1,024 tokens.

## Run it

Made and tested on Windows 11 with Python 3.12, no GPU needed. This task has its own pinned `requirements.txt`. Run everything from this folder:

```
cd task2-summarization
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m src.charts
```

The tests check the code and compare the saved scores with the scores of each article. The first run downloads the sentence splitter of NLTK. `src.charts` draws the charts again from the saved results.

**Slower commands** (optional)

- `python -m src.data` downloads the test split and confirms that the same sample comes out.
- `python -m src.evaluate news` and `python -m src.evaluate billsum` refuse to run, because the scores are already saved.
- The models need a GPU. `python -m src.kaggle_jobs test` writes the notebook that was used. It needs a file `kaggle_work/user.json` with your Kaggle name: `{"user": "..."}`.
- `src.reading`, `src.writers` and `src.bill_checks` need the summaries of the notebooks. They are not published, because the news summaries are mostly copied from the articles.

**Files to look at**

| Path | What it holds |
|---|---|
| [`reports/results/metrics.json`](reports/results/metrics.json) | All news scores, intervals and settings |
| [`reports/results/per_article.json`](reports/results/per_article.json) | The scores of each article, by ID |
| [`reports/results/checks.json`](reports/results/checks.json) | The automatic checks of facts and copying |
| [`reports/results/reading.json`](reports/results/reading.json) | The automatic reading, with the notes in [reading_notes.txt](reports/results/reading_notes.txt), [reading_corrections.txt](reports/results/reading_corrections.txt) and [flags_notes.txt](reports/results/flags_notes.txt) |
| [`reports/results/writers.json`](reports/results/writers.json) | The writers that BART adds, compared with the human summaries |
| [`reports/results/data.json`](reports/results/data.json) | Lengths, duplicates and cut articles |
| [`reports/results/billsum.json`](reports/results/billsum.json) | The scores of bonus 2 |
| [`reports/results/bill_checks.json`](reports/results/bill_checks.json) | Bonus 2: memory and wrong numbers, with the notes in [bill_flags_notes.txt](reports/results/bill_flags_notes.txt) |
| [`docs/`](docs/) | Decisions, guesses and paper notes |

## Reproducibility

Seed 42 · Datasets and models pinned by revision in `config.yaml` · Kaggle: Tesla T4, PyTorch 2.11.0, Transformers 5.20.2 · Saved results in `reports/results/`. Another GPU can change a few words in the summaries.

## Attribution and licence

- **CNN/DailyMail:** the dataset card gives the Apache 2.0 licence. The articles belong to CNN and the Daily Mail, so only IDs, scores and short extracts are published here.
- **BillSum:** CC0 1.0 (public domain).
- **Models:** bart-large-cnn (MIT), distilbart-cnn-6-6 (Apache 2.0), MiniCheck-RoBERTa-Large (MIT).
- The code and reports are under the [MIT licence](LICENSE).
