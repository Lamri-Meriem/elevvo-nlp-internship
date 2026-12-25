# Papers

Opened on 2026-12-25. The "Covered" line says which parts these notes are based on. The notes were
written during an unattended run and were not checked by hand.

## 1. Get To The Point (See, Liu and Manning, ACL 2017)
- **Link:** https://arxiv.org/abs/1704.04368
- **Covered:** abstract, start of the introduction, data (Section 4), experiments and Table 1, discussion (Section 7).
- **Problem:** older neural summarizers invent facts and repeat themselves.
- **Idea:** a model that can either write a new word or copy one from the article.
- **Useful here:**
  - It is the paper behind the version of CNN/DailyMail with real names, used in this task.
  - "First 3 sentences" got 40.34 / 17.70 / 36.57 (ROUGE-1, 2, L), better than their best model.
  - Reading only the first 400 tokens gave better scores than reading 800, because news puts the main facts first.
  - Their model copied whole sentences 35% of the time, the human summaries 1.3%.
- **Limits:** one human summary per article. The authors say that ROUGE rewards "safe" choices such as the first sentences.

## 2. BART (Lewis et al., 2019)
- **Link:** https://arxiv.org/abs/1910.13461
- **Covered:** abstract, start of the introduction, Tables 2 and 3, the text on training data and on generation tasks (Section 5).
- **Problem:** one pretrained model for both understanding and writing text.
- **Idea:** damage a text (hide words, mix the sentences) and train an encoder-decoder to repair it.
- **Useful here:** the reference scores on CNN/DailyMail: 44.16 / 21.28 / 40.90. The pretraining data is 160 GB of "news, books,
  stories, and web text", so it can also hold news articles of this dataset.
- **Limits:** the paper does not list the news sites.

## 3. ROUGE (Lin, 2004)
- **Link:** https://aclanthology.org/W04-1013/
- **Covered:** abstract, ROUGE-N and ROUGE-L (Sections 1 to 3).
- **Problem:** judging summaries by people takes thousands of hours.
- **Idea:** count the words, pairs of words, or longest common sequences shared with a human summary. For a whole summary,
  each reference sentence is compared with all the sentences of the output (the "union" used by ROUGE-Lsum).
- **Useful here:** the original measure is a recall. Today's papers report F1, as this task does.
- **Limits:** it only counts words. A summary with a wrong name can score high.

## 4. TextRank (Mihalcea and Tarau, EMNLP 2004)
- **Link:** https://aclanthology.org/W04-3252/
- **Covered:** the part on sentence extraction (Section 4), without all the formulas, which the PDF text does not show well.
- **Problem:** find the important sentences without any training.
- **Idea:** each sentence is a point. Two sentences that share words are linked, and PageRank finds the best connected ones.
  Shared words are divided by the length of the two sentences "to avoid promoting long sentences".
- **Useful here:** the method of bonus 1.
- **Limits:** it does not know that the start of a news article matters more.

## 5. BillSum (Kornilova and Eidelman, 2019)
- **Link:** https://arxiv.org/abs/1910.00523
- **Covered:** the text up to the start of Appendix A.
- **Problem:** US bills are long and technical, and there was no summarization dataset for them.
- **Idea:** 22,218 bills of the US Congress with the summaries of the Congressional Research Service, and 1,237 bills of California.
- **Useful here:** the data of bonus 2. The authors removed bills that were more than 96% similar, and kept the remaining bills with
  the same title in the training part. TextRank got 34.35 / 17.77 / 27.80 with another ROUGE program and summaries of up to
  2,000 characters.
- **Limits:** a bill that comes back with some changes can still be in both training and test.

## 6. Neural Text Summarization: A Critical Evaluation (Kryściński et al., 2019)
- **Link:** https://arxiv.org/abs/1908.08960
- **Covered:** Sections 1 and 2, the position of important sentences and the noise in the data (3.2, 3.3), factual errors (4), and
  the start of Section 5.
- **Problem:** scores on CNN/DailyMail stopped improving, and nobody checked the facts.
- **Idea:** test the data, the metric and the models separately.
- **Useful here:** people found factual problems in 60 of 200 summaries (30%) of models from before BART. 5.92% of the validation and 4.19% of the
  test examples have a noisy reference, for example "READ: ..." links.
- **Limits:** it does not test BART or later models.

## 7. MiniCheck (Tang, Laban and Durrett, 2024)
- **Link:** https://arxiv.org/abs/2404.10774
- **Covered:** abstract, start of the introduction, Table 2 and the lines on the threshold.
- **Problem:** checking generated text against a document with a very large model is expensive.
- **Idea:** small models trained on examples made for this purpose.
- **Useful here:** the RoBERTa version is the automatic fact check of this task. The default threshold is 0.5.
- **Limits:** its balanced accuracy in Table 2 is only 63.7% on summaries of CNN/DailyMail, and 70.8% on XSum (50% is chance). So it is a hint, not
  a judge.

## 8. Pre-trained Summarization Distillation (Shleifer and Rush, 2020)
- **Link:** https://arxiv.org/abs/2010.13002
- **Covered:** abstract, introduction, Tables 6 and 7.
- **Problem:** the big summarizers are slow.
- **Idea:** keep a part of the layers of BART and train again on the same data.
- **Useful here:** distilbart-cnn-6-6, the small model of bonus 2, comes from this work. On CNN/DailyMail it gets ROUGE-2 20.17,
  against 21.08 for the full BART.
- **Limits:** speed was measured on other hardware.
