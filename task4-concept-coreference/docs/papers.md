# Papers

Opened on 2026-12-25. The "Covered" line says which parts these notes are based on. The notes were
written by Claude during an unattended run and were not checked by hand.

## 1. SciCo (Cattan et al., AKBC 2021)
- **Link:** https://arxiv.org/abs/2104.08809 (version 3)
- **Covered:** full text, Appendix A and B, and the scoring part of Appendix C. Figures were not inspected.
- **Problem:** link mentions of the same concept across papers, and find parent-child links between concepts.
- **Idea:** a dataset of "topics". Each topic holds mentions that were retrieved because they look related.
  Four annotators with a computer science background made the clusters and the links.
- **Useful here:**
  - A child concept *implies* its parent: a text about "BERT model" is also about "neural language model"
    (Section 2.1). The bonus uses this to define a relevant paper.
  - The candidates were found with a Sentence-BERT-style model, by cosine similarity of the **mention text only**,
    among *distinct* mentions (Appendix A.2). So the wrong pairs are already similar for an embedding, and
    identical texts are rare.
  - `hard_10` and `hard_20` are the topics where an edit-distance baseline scores worst (Section 5.2).
  - Clusters are built by average linkage, with the threshold chosen on validation (Appendix B).
- **Published test scores (CoNLL F1):** edit distance 53.3, best model 77.2, agreement between annotators 82.7
  (Tables 3 and 5). Pairwise F1 is not reported. Concepts with a single mention are left out of these scores (Appendix C).
- **Cost:** the best model was trained on 8 V100 GPUs and scores every pair of paragraphs. Not possible here.
- **Limits:** mentions are given, not detected. Topics are small and chosen, so this is easier than searching all papers.

## 2. Sentence-BERT (Reimers and Gurevych, EMNLP 2019)
- **Link:** https://arxiv.org/abs/1908.10084 (version 1)
- **Covered:** Sections 1 to 4, 7 and 8.
- **Problem:** BERT must read both texts together, so comparing 10,000 sentences takes about 65 hours.
- **Idea:** train BERT so that one vector per text can be compared with cosine similarity. The same job takes seconds.
- **Useful here:** the reason for using sentence embeddings, and for not using plain BERT vectors, which do badly.
- **Limits:** the vector is made without seeing the other text, so fine differences can be lost. The paper tests
  sentences, not two- or three-word names.

## 3. SPECTER (Cohan et al., ACL 2020)
- **Link:** https://arxiv.org/abs/2004.07180 (version 4)
- **Covered:** Sections 1 to 8, without the appendix.
- **Problem:** general models do not capture how papers relate to each other.
- **Idea:** start from SciBERT and train so that a paper is close to the papers it cites. The input is "title [SEP] abstract".
- **Useful here:** the scientific model of the comparison.
- **Limits:** it is made for whole papers. Using it on short mentions is outside its purpose, so a weak result here
  would not say that SPECTER is bad at its own task. It is trained with L2 distance; I use cosine for both models.

## 4. Realistic Evaluation Principles for Cross-document Coreference (Cattan et al., *SEM 2021)
- **Link:** https://arxiv.org/abs/2106.04192
- **Covered:** Sections 1 to 5, without the appendix.
- **Idea:** common tests are too easy. Concepts that appear only once ("singletons") raise the CoNLL score even for a
  system that links nothing, and staying inside a topic avoids the ambiguity problem.
- **Useful here:** a reason to prefer pairwise F1, where "every mention alone" scores 0, and to read CoNLL F1 with care.
- **Limits:** the experiments are on news events, not on scientific concepts.

## 5. SciCo-Radar (Forer and Hope, 2024, version 3 of 2026)
- **Link:** https://arxiv.org/abs/2409.15113
- **Covered:** Sections 1 to 4.2, without the appendix.
- **Idea:** a language model writes a definition of each mention, and a fine-tuned 7B model compares them.
- **Published test scores (CoNLL F1):** 82.07 on all topics and 71.90 on the hardest 10%.
- **Useful here:** the most recent score on SciCo I found, and a sign that training on SciCo helps much more than prompts.
- **Cost:** a 7B model and definitions made by a language model. Not possible on this laptop.
