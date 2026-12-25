# Papers

Opened on 2026-12-25. The "Covered" line says which parts these notes are based on. The notes were
written during an unattended run and were not checked by hand.

## 1. Parallel Global Voices (Prokopidis et al., LREC 2016)
- **Link:** https://aclanthology.org/L16-1144/
- **Covered:** full text up to the experiment on finding document pairs (Section 5), which this task does not use.
- **Problem:** make free parallel text from the Global Voices sites, where volunteers write and translate news.
- **Idea:** articles are paired by the links between translations. Sentences are then aligned by a program (Maligna), with
  up to two sentences on one side for one on the other.
- **Useful here:**
  - No person checked the sentence pairs, so some references can be wrong.
  - Most originals are in English, but the authors "did not find a way to reliably identify the source language" of a
    translation, and some translations went through a third language.
  - The site was crawled in July-August 2015 and January 2016. English-French has 14,930 document pairs and 393,686
    sentence pairs. The Hugging Face version has 342,060.
- **Limits:** the paper gives no measured quality for the sentence pairs.

## 2. A Call for Clarity in Reporting BLEU Scores (Post, WMT 2018)
- **Link:** https://aclanthology.org/W18-6319/
- **Covered:** full text.
- **Problem:** BLEU has settings, and many papers do not report them.
- **Idea:** changing only how the reference is processed moved BLEU by up to 1.8 points. SacreBLEU does this step
  itself and prints a signature with the settings.
- **Useful here:** the reason for saving the signature, and for never editing the reference in the main score.
- **Limits:** the paper is about reporting, not about how well BLEU follows human judgement.

## 3. chrF (Popović, WMT 2015)
- **Link:** https://aclanthology.org/W15-3049/
- **Covered:** full text.
- **Problem:** word matching gives nothing for a word that is almost right.
- **Idea:** compare groups of characters (up to 6), and combine precision and recall. A setting, beta, gives more weight to recall.
- **Useful here:** a wrong ending ("arrêté" and "arrêtée") costs less than in BLEU. For translation from English into
  French, the agreement with people on single sentences was low for every metric in the table (0.25 to 0.30, Kendall's tau).
- **Limits:** the paper tests beta 1 and 3. SacreBLEU uses 2 by default.

## 4. Tangled up in BLEU (Mathur et al., ACL 2020)
- **Link:** https://arxiv.org/abs/2006.06264 (version 2)
- **Covered:** abstract, introduction, the part on comparing pairs of systems (Section 5) and the conclusion.
- **Problem:** can a difference in BLEU be trusted?
- **Idea:** compare the metric differences with human judgement for many pairs of systems.
- **Useful here:** when BLEU differed by 0 to 3 points and the difference was significant, people saw no significant
  difference in more than half of the pairs. Between 3 and 5 points, it was still about a quarter. The authors prefer chrF,
  YiSi-1 or ESIM to BLEU, and ask for human evaluation before important conclusions.
- **Limits:** systems and data of the 2019 WMT campaign, not this data.

## 5. OPUS-MT (Tiedemann and Thottingal, EAMT 2020)
- **Link:** https://aclanthology.org/2020.eamt-1.61/
- **Covered:** full text (2 pages).
- **Problem:** free translation models for many languages.
- **Idea:** one standard Transformer recipe, with 6 layers and 8 heads, trained on the free parallel texts of OPUS.
- **Useful here:** the source of the training data of both models. OPUS also distributes Global Voices, so the models may have
  seen these sentences.
- **Limits:** the paper does not list the corpora used for each model.

## Opened only for one question
- **NLLB (2022), https://arxiv.org/abs/2207.04672:** Appendix E.1.1 says that its main training data "was largely
  downloaded via OPUS", and Table 52 lists GlobalVoices by name. So NLLB would not have been a cleaner choice for the
  second model.
