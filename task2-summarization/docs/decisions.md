# Decisions

All of these were **chosen during an unattended run, to review**, except where the brief is named. The commit history shows which
ones came before the scores of the test sample.

| # | Decision | Alternatives | Reason | Status |
|---|---|---|---|---|
| 1 | Main metric: ROUGE-2 F1. ROUGE-1 and ROUGE-Lsum are always next to it (from the brief). | ROUGE-1 or ROUGE-L as the main one | Pairs of words are harder to get by luck: on 300 validation articles, the reference of another article gets 10.5 in ROUGE-1 but only 0.8 in ROUGE-2. | To review |
| 2 | Sample: 3,000 random articles of the official test split (seed 42), and 200 of the validation split, the pilot, to try the code. | All 11,490 articles | Enough for intervals of about half a point, and time is limited. | To review |
| 3 | Main model: bart-large-cnn, with its own default settings. | T5, Pegasus, distilbart | BART reads 1,024 tokens, and the paper gives scores to compare with. T5 was made for 512 tokens. | To review |
| 4 | Cleaning: only spaces and line breaks. The text is not changed otherwise, also not the "(CNN)" at the start of some articles. | Remove "(CNN)" and site notices | Every system reads the same text, and the scores can be compared with the papers. | To review |
| 5 | Long articles are cut after 1,024 tokens, the limit of BART. | Split the article in pieces | The brief asks for it. Decision 6 tests one other way. | To review |
| 6 | Does cutting hurt? Four views: (a) the articles that were cut against the others; (b) articles just above and just below the limit; (c) the same articles with 512 and 256 tokens, and with the most central sentences of the whole article (TextRank) instead of the start; (d) how much of the human summary is only in the part that was cut. | Compare only (a) | (a) alone is not fair: long articles are harder for every system. | To review |
| 7 | Extractive systems: first 3 sentences, TextRank with 3 sentences, 3 random sentences, and an oracle that knows the human summary. | Gensim | Gensim removed its summarizer in version 4. TextRank is about 30 lines here, and tested. All use 3 sentences, like the baseline. | To review |
| 8 | TextRank ignores very common words and the endings of words. Its other settings come from the paper. | Tune it on validation | No improvement loop in this task. | To review |
| 9 | 95% intervals: 2,000 resamples of the articles. Two systems are compared on the same articles and the same resamples. | The ROUGE package's own option | It gives the interval of the difference too. | To review |
| 10 | Facts: four automatic checks (numbers, names, new combinations of names, site notices), on BART **and on the human summaries**. The first 3 sentences are a control and must get no flag. | Only read examples | A check can be wrong. The same count on human summaries shows how to read it. | To review |
| 11 | MiniCheck gives a second opinion for each sentence. The summary of another article is the control. | A bigger judge model | Free, small and made for this. Its paper gives 63.7% balanced accuracy on news summaries, so it is only a hint. | To review |
| 12 | An automatic reading of 40 random summaries against their articles, before the scores are computed. | Read the worst scores | The worst scores show the worst references. A random draw gives a real rate. | To review |
| 13 | Near-duplicate: at least half of the groups of 8 words of a test article are in **one** training article. The scores are also given without them. | Exact copies only | News sites publish small updates of the same story. | To review |
| 14 | Bonus 2: BillSum, summaries of US bills (CC0). | XSum (its card says "unknown" licence), DialogSum (non-commercial licence, and dialogues like SAMSum), arXiv papers (no licence on the card) | Clear licence, long texts, and very different from news. | To review |
| 15 | Bonus 2: distilbart-cnn-6-6, 2 epochs, learning rate 3e-5, no search for better settings. The last epoch is always used. | t5-small, a bigger distilbart | Small, already a summarizer, and it reads 1,024 tokens. | To review |
| 16 | Bills that look like a test or validation bill of this task, or have the title of a test bill, are removed from training. | Keep the official split as it is | The paper says that some bills come back with changes. They would make "after" look better than it is. | To review |
| 17 | The same writing settings before and after fine-tuning, up to 400 tokens. Two controls: the first sentences up to the average length of a training summary, and the old model forced to write at least 200 tokens. | The default limit of 142 tokens | The human summaries of bills are long. Without the controls, a part of the gain could be only length. | To review |
