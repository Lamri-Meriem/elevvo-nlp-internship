# Task 4 – Cross-Document Scientific Concept Coreference

**Status:** ✅ Done, including the bonus (do parent and child links help navigation?)

This task is a Python project, not a notebook: the code is in `src/`, the tests in `tests/` and the results in `reports/`.

**In short:** a small sentence model trained on SciCo groups the mentions of one concept with a pairwise F1 of **0.67** on the test set, against 0.12 for the exact string. It is still weak on the harder cases: names with no word in common, and the dataset's hardest topics.

## 1. Goal

The same method or task has many names in different papers: "NLI methods", "Natural Language Inference recognition". Given mentions from many computer-science papers, group the ones that name the same concept, so that a literature search can find all the papers about it.

A **mention** is a few words in a paper. A **cluster** is a group of mentions of one concept. Mentions are compared only inside the same **topic**, a small collection prepared by the dataset.

## 2. Papers / references

- **[Cattan et al., SciCo (2021)](https://arxiv.org/abs/2104.08809):** the dataset. It also uses average linkage, and defines a child concept as one that implies its parent. I use this in the bonus.
- **[Reimers and Gurevych, Sentence-BERT (2019)](https://arxiv.org/abs/1908.10084):** one vector per text, compared with cosine similarity.
- **[Cohan et al., SPECTER (2020)](https://arxiv.org/abs/2004.07180):** the scientific model. It is made for titles and abstracts, not for short names.
- **[Cattan et al., Realistic Evaluation Principles (2021)](https://arxiv.org/abs/2106.04192):** why concepts with a single mention can inflate a score.
- **[Forer and Hope, SciCo-Radar (2024)](https://arxiv.org/abs/2409.15113):** the most recent published score on SciCo that I found.

Notes on each paper are in [docs/papers.md](docs/papers.md).

## 3. Data

[SciCo](https://huggingface.co/datasets/allenai/scico), Parquet files, with the splits of the dataset. No topic is in two splits.

| | Train | Validation | Test |
|---|---|---|---|
| Topics | 221 | 100 | 200 |
| Mentions | 10,922 | 4,873 | 10,423 |
| Clusters | 4,079 | 1,747 | 3,711 |
| Pairs of mentions inside a topic | 284,400 | 124,579 | 282,176 |
| Pairs that are the same concept | 12.5% | 14.1% | 14.0% |

**Mention text.** Each span is `[start, end, cluster_id]`, and the end is **inclusive**: the text is `tokens[start:end + 1]`. This was checked on real examples and has a test.

**Oddities found**
- **Shared words are a strong clue.** On validation, 89% of the matching pairs share at least one word, against 47% of the other pairs. But only 7% have exactly the same text.
- **One test topic has wrong spans** (topic 1034, 63 mentions): they point one paragraph too far. I corrected them with another field of the dataset, before any score.
- **Papers are shared between splits.** 23% of the test mentions come from a paper that is also in training, and 8% have a text that is also in training. So I also score the pairs without any of them.
- **Between one paper in five and one in six has no id.** I use the end of its url, then its title.
- The dataset card gives other counts than the file for the validation split (1,867 clusters on the card, 1,747 in the file).

## 4. Baselines

Test set, all pairs. Thresholds were chosen on validation.

| Baseline | Precision | Recall | F1 |
|---|---|---|---|
| Every mention alone | – | 0.00 | 0.00 |
| All in one cluster | 0.14 | 1.00 | 0.25 |
| **Exact string** (lower case, no punctuation) | 0.92 | 0.06 | 0.12 |
| Edit distance, average linkage | 0.47 | 0.55 | 0.50 |
| Word overlap, average linkage | 0.52 | 0.53 | 0.53 |
| Exact clusters, shuffled (must fail) | 0.16 | 0.01 | 0.02 |

The exact string is almost always right, but it finds only 6% of the matches. The shuffled control is close to chance, as it should be.

## 5. Model(s)

| Model | What it is |
|---|---|
| General | `all-mpnet-base-v2`, as downloaded |
| Scientific | `allenai-specter`, as downloaded |
| **Final** | The general model, trained by me on the SciCo training topics: 3 epochs, 92 minutes on a laptop CPU |

**How matches become clusters**
1. Each mention becomes a vector. The similarity of two mentions is the cosine of their vectors.
2. **Average linkage:** every mention starts alone. The two groups with the highest average similarity are joined, again and again, until the best average is below the threshold.
3. The threshold is the one with the best pairwise F1 on validation (0.60 for the final model).

I compared this with **connected components**, where every pair above the threshold is a link and all linked mentions become one group. One wrong link then joins two whole groups.

**How I chose, on validation (pairwise F1)**

| | Mention, average linkage | Mention, connected components | Mention + sentence, average linkage | Mention + sentence, connected components |
|---|---|---|---|---|
| General model | **0.637** | 0.589 | 0.482 | 0.392 |
| SPECTER | 0.596 | 0.555 | 0.412 | 0.351 |

![F1 for each threshold](reports/figures/validation_thresholds.png)

*Average linkage has the higher peak and is less sensitive to the threshold.*

**Four ideas to improve it.** The rule was fixed before: keep an idea only if the 95% interval of its gain is above zero.

Ideas 1 and 2 are compared with the general model as downloaded, ideas 3 and 4 with the trained model.

| Idea | Change in F1 on validation | Kept |
|---|---|---|
| 1. Remove filler words such as "method" | -0.001 [-0.022, +0.020] | No |
| 2. Train the model on SciCo | **+0.077** [+0.049, +0.104] | **Yes** |
| 3. Mix in word overlap | -0.003 [-0.022, +0.020] | No |
| 4. Write abbreviations in full ("NLI" becomes "natural language inference") | +0.014 [-0.015, +0.043] | No |

The guesses made before each test and the details are in [docs/experiments.md](docs/experiments.md).

## 6. Results

The test set was used for one final run, after the choices were committed. The score is computed over **all pairs** of the 200 topics together. Intervals in brackets are 95%, made by drawing topics at random 1,000 times.

| System | Precision | Recall | F1, all pairs | Average F1 per topic |
|---|---|---|---|---|
| Exact string | 0.92 [0.89, 0.93] | 0.06 [0.05, 0.07] | 0.12 [0.10, 0.13] | 0.16 [0.14, 0.17] |
| Word overlap | 0.52 [0.48, 0.56] | 0.53 [0.47, 0.59] | 0.53 [0.49, 0.56] | 0.51 [0.48, 0.53] |
| SPECTER | 0.54 [0.50, 0.57] | 0.59 [0.54, 0.64] | 0.56 [0.53, 0.59] | 0.55 [0.53, 0.58] |
| General model | 0.58 [0.54, 0.62] | 0.61 [0.56, 0.67] | 0.60 [0.57, 0.63] | 0.59 [0.56, 0.61] |
| **General model trained on SciCo (final)** | **0.70** [0.67, 0.74] | **0.64** [0.58, 0.70] | **0.67** [0.63, 0.71] | **0.67** [0.65, 0.69] |

![Pairwise F1 of each system](reports/figures/test_systems.png)

*The trained model has the best F1. Adding the sentence makes both models worse than counting shared words.*

**What the test confirms** (gain in F1, all pairs)

| Question | Gain |
|---|---|
| Final model instead of the general model as downloaded | +0.076 [+0.051, +0.102] |
| General model instead of word overlap | +0.071 [+0.044, +0.100] |
| Average linkage instead of connected components | +0.045 [+0.004, +0.084], just above zero |
| General model instead of SPECTER | +0.035 [+0.010, +0.060] |
| Mention only instead of mention + sentence | +0.129 [+0.087, +0.165] |

The last three rows use the general model, and the mention-only and average-linkage settings where they are not the question.

**The harder cases** (pairwise F1)

| Pairs | Exact string | Word overlap | General model | Final model | Final minus general |
|---|---|---|---|---|---|
| All | 0.12 | 0.53 | 0.60 | **0.67** | +0.076 [+0.051, +0.102] |
| Different wording | 0.00 | 0.50 | 0.57 | **0.65** | +0.080 [+0.053, +0.108] |
| Papers and texts not in training | 0.11 | 0.57 | 0.63 | **0.69** | +0.065 [+0.039, +0.090] |
| Hardest 20% of topics (40) | 0.04 | 0.45 | 0.51 | 0.54 | +0.028 [-0.027, +0.089] |
| Hardest 10% of topics (20) | 0.02 | 0.39 | 0.48 | 0.47 | -0.002 [-0.081, +0.106] |
| No shared word | 0.00 | 0.00 | 0.19 | 0.16 | -0.025 [-0.058, +0.009] |

"Different wording" means that the texts differ after normalizing. "Hardest" is a flag of the dataset: the 10% or 20% of test topics where an edit-distance baseline scores worst. So methods that compare letters or words are expected to drop there.

![Harder cases](reports/figures/test_wording.png)

*These four systems all drop on the hardest topics, and find little when two names share no word.*

**What the test does not confirm.** On validation, training also helped on the hardest 20% of topics (0.53 to 0.68) and on pairs with no shared word (0.25 to 0.36). On test, neither gain is clear. The overall F1 is also lower than on validation (0.71), where the model and threshold were chosen.

**Idea 4 on test.** I declared it as a second system before the test. Overall it changes nothing clear: F1 0.677, a gain of +0.004 [-0.007, +0.016]. But on pairs with no shared word, F1 goes from 0.16 to 0.37 (+0.207 [+0.096, +0.315]). This has a price and a limit:
- False merges rise from 10,659 to 12,912, and precision falls from 0.70 to 0.67.
- The gain comes from few topics: 18 of the 200, counted by the independent review of this work after the test.
- The long form is sometimes wrong, because I take the most frequent one in the topic without checking the mention. In one validation topic about genetic algorithms, "GA or SA" becomes "genetic algorithm or service application".

It cannot replace the final system now, but it is a lead for the next version.

**Reference points.** Published papers use another score, CoNLL F1. The SciCo paper reports 77.2 for its best model and 82.7 between annotators, and SciCo-Radar reports 82.1. **My planned number, 79.8, is not comparable with them.** It counts the concepts with a single mention, which are easy points, and the SciCo paper leaves them out.
- Without them, the final model goes from 80.2 to 76.9 on validation. On test, the independent review computed about 75.7 from my saved clusters. This was found after the test and changed nothing in the system.
- Even then, the set-ups differ: my edit-distance baseline stays well above the paper's 53.3. So I do not rank my system against theirs.

## 7. Error analysis

Final model on test, counted in pairs of mentions: 25,425 right matches, 10,659 false merges and 14,007 missed matches.

![Errors on test](reports/figures/test_errors.png)

*Most false merges join a concept with a more general or more specific one. Most missed matches still share some words.*

| Error | Mention A | Mention B | What the dataset says |
|---|---|---|---|
| False merge | Saliency detection | video-level saliency detection | B is a more specific concept |
| False merge | video anomaly detection | camera anomaly detection | Two concepts below the same broader concept |
| False merge | Region-based Fully ConvNet ( R-FCN ) | Region-based fully convolutional networks | Two concepts below the same broader concept |
| False merge | inception mode | Inception architecture | Not linked. A is about how teams work |
| Missed | DDPG algorithm | deep deterministic policy gradient algorithm | Same concept, abbreviation |
| Missed | Mask - RCNN | region-based convolutional network | Same concept, no shared word |
| Missed | Distributed word representations | embedding layer | Same concept, no shared word |
| Missed | entropy decoding | toentropy decoding | Same concept, broken text in the source |

- **In 57% of the false merges, one concept is above the other** (6,033 pairs), directly or through other concepts. The two names are close, but one is more precise.
- **Some merges may be right.** The two R-FCN names look like one method, but the dataset puts them in two clusters. I did not measure how often this happens.
- **28% of the missed matches share no word** (3,920 pairs). The model finds only 400 of these 4,320 pairs.

More examples, with their sentences, are in [errors_test.json](reports/results/errors_test.json). They were picked at random for each kind of error.

## 8. Limits & caveats

**The data**
- **The mentions are given.** A real tool must first find them in the papers.
- **The topics are small and prepared.** Searching among all papers is harder.
- **Some gold clusters may be wrong or debatable,** and I do not know how many.
- **Papers are shared between splits.** On pairs without any shared paper or text, the gain of training is a little smaller, but still clear.

**The method**
- **Validation was used many times:** for the threshold of every system and idea, the choice of the system, the epoch, the four ideas, and the settings of the bonus. The drop from 0.71 to 0.67 on test may come partly from this.
- **Big clusters count more** in the main score, because they have more pairs. The average per topic does not have this problem, and it gives the same order for the systems in the results table.
- **The final system has only one training run,** with one seed and one setting. I did not measure how much another seed would change.
- **SPECTER is used outside its purpose.** This is not a result about scientific models in general.
- **The sentence was added in the simplest way.** This does not show that context is useless.
- **In the bonus, a relevant paper is defined by the dataset's links,** and not by real users. The starting concepts are also chosen with these links.

**What was not checked by hand**
- The work was done by Claude during an unattended run. The choices are listed in [docs/decisions.md](docs/decisions.md) to be reviewed.
- The paper notes, the causes of the errors and the examples were not verified by hand.

**The install**
- **A fresh install was tested** on the same laptop: new clone, new environment, no cached packages. The installation, the data download, the 35 tests and the charts all worked, and the charts were identical. Installing took about 20 minutes, mostly downloads.
- **The slow commands were not repeated there.** The models were not downloaded again, and the training and the validation experiments were not run again. Other computers and systems were not tried.

## 9. What I learned

- The exact string is precise (0.92) but finds only 6% of the matches. Different names are the normal case here, not the exception.
- Counting shared words is a strong baseline (0.53). Without it, the general model (0.60) would look much better than it is.
- Training on the right data helped more than every other idea I tried, and it mostly removes false merges: 17,466 before, 10,659 after.
- A gain on a small group can disappear. Only 10 of the 100 validation topics have the "hardest 20%" flag, and the large gain there was not confirmed on test.
- A better average can hide a weak point. The final model is not better than the original one on names with no shared word.

## 10. Next steps / bonus

**Bonus done: do parent and child links help navigation?**

A simple search task: start from one mention and open the papers a strategy points to. A paper is relevant if it mentions the same concept or a more specific one. The links between clusters are **predicted** by a small logistic regression (F1 0.31, so they are weak). The control has no links: it opens the **same number** of papers, with the closest mentions first.

Test set, 5,174 searches that start from a concept with something below it:

All searches are counted together, so a concept with many papers counts more.

| Strategy | Relevant papers found | Papers opened | Opened papers that are relevant |
|---|---|---|---|
| Same cluster | 34% | 8.6 | 90% |
| + parents | 44% | 13.7 | 73% |
| + children | 58% | 18.8 | 70% |
| No links, same cost as "+ children" | 58% | 18.8 | 70% |
| + both | 67% | 23.9 | 64% |
| No links, same cost as "+ both" | 68% | 23.9 | 64% |

![Navigation](reports/figures/test_navigation.png)

*Child links find no more than the closest mentions do, for the same number of papers opened.*

- **Against the cluster alone,** child links find many more relevant papers: +0.24 [+0.21, +0.26], at about twice the cost.
- **Against the control,** they bring nothing: +0.000 [-0.009, +0.010].
- **With a wider definition,** where papers about broader concepts are relevant too, links are worse than the control: -0.025 [-0.033, -0.017] for children, and -0.019 [-0.026, -0.012] for both. This definition was also fixed before any score.
- **Parents alone** were compared only with the cluster, not with a control at the same cost.
- **A simple word rule** for the links ("the parent's words are all in the child") beat the control by a very small margin on validation: +0.007 [+0.002, +0.012]. It finds far fewer links and was not chosen for the test.
- **Better links could help.** With the clusters and links of the dataset, children beat the control by +0.15 [+0.13, +0.17]. This is a ceiling and not a result, because these links also define what is relevant.

**Not done yet**
- Test idea 4 again on new data, because it helps on names with no shared word.
- Predict the parent-child links with a stronger model that reads both mentions together, then repeat the search task.
- Train with several seeds, to see how stable the score is.
- Find the mentions automatically, instead of using the given ones.

## Run it

Made and tested on Windows 11 with Python 3.12, no GPU needed. This task has its own pinned `requirements.txt`. Run everything from this folder:

```
cd task4-concept-coreference
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.data
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m src.charts
```

`src.data` downloads the dataset and checks it. The tests need it. `src.charts` draws the charts again from the saved results.

**Redo the validation experiments** (optional and slow: about 4 hours on a laptop). These commands overwrite the validation files in `reports/results/`.

```
.venv\Scripts\python.exe -m src.shortcuts
.venv\Scripts\python.exe -m src.embed validation
.venv\Scripts\python.exe -m src.experiments
.venv\Scripts\python.exe -m src.compare
.venv\Scripts\python.exe -m src.errors general_mention_average
.venv\Scripts\python.exe -m src.ideas clean
.venv\Scripts\python.exe -m src.finetune
.venv\Scripts\python.exe -m src.ideas finetune
.venv\Scripts\python.exe -m src.ideas mix 3
.venv\Scripts\python.exe -m src.ideas abbreviations 3 1
.venv\Scripts\python.exe -m src.ideas new_papers
.venv\Scripts\python.exe -m src.embed train mention general
.venv\Scripts\python.exe -m src.bonus
```

- **Before training again,** delete `models/finetuned/` and the files `data/embeddings/validation_finetuned_*`. They are reused if they exist.
- `src.ideas new_papers` and `src.bonus` read the choices in `frozen.json`. `python -m src.freeze` wrote this file. It now refuses to run, and so does `python -m src.final test`, because the test set has already been used.

**Files to look at**

| Path | What it holds |
|---|---|
| [`reports/results/clusters_test.json`](reports/results/clusters_test.json) | The submitted clusters of the final system |
| [`reports/results/clusters_exact_test.json`](reports/results/clusters_exact_test.json) | The clusters of the exact string |
| [`reports/results/test.json`](reports/results/test.json) | All test scores, for all 16 systems |
| [`reports/results/errors_test.json`](reports/results/errors_test.json) | Error counts and examples |
| [`reports/results/bonus_test.json`](reports/results/bonus_test.json) | The search task |
| [`reports/results/frozen.json`](reports/results/frozen.json) | The choices made before the test |
| [`docs/`](docs/) | Decisions, experiments and paper notes |

## Reproducibility

Seed 42 · Dataset and models pinned by revision in `config.yaml`, with a checksum for each data file · Saved metrics in `reports/results/`.

The trained model (about 400 MB) and the vectors are not in git. `src.finetune` makes the model again in about 1.5 hours. On another computer, the scores can differ slightly.

## Licence

The code and reports of this task are under the [MIT licence](LICENSE). SciCo, including the examples quoted here and in the results, and the two models belong to their authors and keep their own licences.
