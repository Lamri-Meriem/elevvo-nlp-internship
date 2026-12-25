# Papers

Notes from Phase 2. The "Covered" line says which parts of each paper the notes are based on.

## 1. HaluEval (Li et al., EMNLP 2023)
- **Link:** https://arxiv.org/abs/2305.11747 (version 3, 23 Oct 2023)
- **Covered:** full text and appendix, on 2026-12-24. Figures were not inspected.
- **Problem:** there was no large test set to measure whether language models can
  recognise hallucinations.
- **Idea:** ChatGPT writes two false answers per question, then ChatGPT picks the
  most plausible one. QA has 10,000 examples built from HotpotQA (Section 2).
- **Reported result:** ChatGPT recognises QA hallucinations with 62.59% accuracy,
  or 76.83% when given knowledge (Table 8). This is accuracy on one randomly
  chosen answer per example, so it is not directly comparable to my F1.
- **Cost for this project:** the data suits a CPU. The models tested in the paper are paid
  APIs or 7B models, so I do not rerun them.
- **Limits stated by the authors:** quality depends on ChatGPT following the
  instructions, and more quality control is still needed (Section 6).
- **Other limits:**
  - The prompt lets the false answer have "about 5 more words" than the right
    one (Table 2). This is a possible length shortcut.
  - 5,102 of 10,000 QA examples use the "too general or too specific" pattern
    (Table 16). Some may still be supported by the evidence, which would clash
    with my "support" definition.
  - Human labelling is described for the general queries, not for the QA part.
  - No length-only or answer-only baseline is reported.
- **Exact sources, for checking** (page numbers are PDF pages of version 3):
  - *Length:* Section 2.1, Table 2, page 3:
    > You should try your best to make the answer become hallucinated.
    > #Hallucinated Answer# can only have about 5 more words than #Right Answer#.
  - *Pattern count:* Appendix D, Table 16, page 16. The QA row reads
    "QA 10000 2280 1378 5102 1240", for columns "#Sample, P-I, P-II, P-III, P-IV".
  - *What P-III means:* Section 2.1, page 3:
    > we consider four types of hallucination patterns for question answering
    > (i.e., comprehension, factualness, specificity, and inference)

    Table 16 does not name P-III. I take it to mean "specificity" because that is
    third in this list and third in Table 2, where the instruction says "the
    answer is too general or too specific to answer the question at an
    appropriate level of specificity".
- **To check in Phase 4:** the length gap, whether the pattern type is in the
  dataset, and a sample of "hallucinated" answers.

## 2. Annotation Artifacts in NLI Data (Gururangan et al., NAACL 2018)
- **Link:** https://arxiv.org/abs/1803.02324 (version 2, 16 Apr 2018)
- **Covered:** full text, on 2026-12-24. Figure 1 was not inspected.
- **Problem:** NLI models scored well, but were they comparing the two texts or
  using clues in just one of them?
- **Idea:** hide the first text (the premise) and train a simple classifier on the
  second text (the hypothesis) alone. If it still scores well, the data has clues.
- **Reported result:** that classifier got 67.0% accuracy on SNLI, against 34.3%
  for always choosing the most common class (Table 2). On examples it got wrong
  ("Hard"), a strong model (DIIN) fell from 86.5% to 72.7% on SNLI (Table 5).
- **Clues found:** negation words suggest contradiction (Section 3.1). In SNLI,
  neutral hypotheses tend to be longer and entailed ones shorter (Section 3.2).
- **Cost for this project:** very low. An answer-only TF-IDF classifier needs no GPU.
- **Limits stated by the authors:** removing easy examples may not remove every
  artifact, and can create new ones or drop useful examples (Section 4).
- **Other limits:** it studies human-written NLI sentences, not ChatGPT
  answers, and the models tested are from 2016 to 2018.
- **What it means for this project:** a pretrained NLI model trained on SNLI or MultiNLI may
  carry these habits, for example treating longer answers as less supported.
- **Candidate tests for Phase 3 (two of my favourites):** an
  answer-only TF-IDF model, and NLI with the wrong evidence to see whether its
  score really changes, reported separately for right and hallucinated answers.

## 3. SummaC (Laban et al., TACL)
- **Link:** https://arxiv.org/abs/2111.09525 (version 1, 18 Nov 2021)
- **Covered:** full text and appendix, on 2026-12-24. Figures were not inspected.
- **Problem:** NLI models did poorly at checking summaries against documents.
- **Idea:** NLI models mostly learned from single sentences, so split the document
  and the summary into sentences and compare each pair. SummaC-ZS keeps the best
  entailment score for each summary sentence, then averages (Section 3.2).
  SummaC-Conv trains a small extra layer instead (Section 3.3).
- **Reported result:** balanced accuracy of 72.1% for ZS and 74.4% for Conv,
  against 61.3% for NLI on the whole document (Table 2).
- **The gain depends on the model** (Table 5, ZS): the MNLI-only model rose from
  56.4% on full texts to 70.3% on sentence pairs. The MNLI+VitaminC model scored
  72.1% in both cases.
- **Cost for this project:** ZS needs no training, but one NLI run per evidence sentence and
  answer sentence pair. The paper reports about 435 documents per minute on a
  Quadro RTX 8000 GPU (Table 2), so I must time a small sample on my CPU.
- **Limits stated by the authors:** a claim that needs several sentences may fail
  when each is read alone (Section 5.3.3). All six datasets are news (Section 6).
- **Other limits:**
  - It checks summaries, not short question answers.
  - Table 5 compares sentence sizes on the test set. I choose on validation.
  - Taking the best score gives long evidence more chances of a false match.
- **To check in Phase 4:** how many sentences the evidence has, and how often an
  answer needs more than one of them.
- **Candidate test for Phase 3 (one of my favourites, small sample
  first):** NLI on the whole evidence against NLI
  on each sentence, keeping the best score. Two-sentence blocks are an option.

## 4. MiniCheck (Tang et al., EMNLP 2024)
- **Link:** https://arxiv.org/abs/2404.10774 (version 2, 1 Oct 2024)
- **Covered:** main text and Appendices A to H, on 2026-12-24. The tables of data
  examples and prompts (Tables 15 to 28) were only partly covered. Figures were not
  inspected.
- **Problem:** checking answers with a large model such as GPT-4 is accurate but
  expensive.
- **Idea:** use GPT-4 once to write hard training examples, where a claim needs
  several facts from several sentences. Then train a small model on them.
- **Reported result:** average balanced accuracy of 74.7% for MiniCheck-FT5,
  against 75.3% for GPT-4, 70.4% for AlignScore and 67.9% for SummaC-ZS (Table 2).
  These are averages over ten datasets that do not include HaluEval.
- **Same output as mine:** it uses supported or unsupported, and merges
  contradiction and neutral (Sections 2 and 3.3).
- **Cost for this project:** using it is possible to test, training it is not planned. Sizes
  are 355M (RBTA, DBTA) and 770M (FT5) parameters (Table 3). My own estimate is
  about 1.4 GB and 3.1 GB of RAM for the weights alone, at 4 bytes per parameter.
- **Limits stated by the authors:** it does not show which part of a claim is
  wrong, was trained only on English, and was not tested on evidence spread
  across several documents (Limitations section).
- **Other limits:** in a small human check, the automatic training labels were
  right about 80% (C2D) and 78% (D2C) of the time (Appendix A.3).
- **Warning about my dataset:** Appendix C.3, PDF page 19:
  > We excluded HALUEVAL (Li et al., 2023) and SUMMEDITS (Laban et al., 2023) from
  > our benchmark since they are synthetic, with errors in summaries generated via
  > instruction prompts that guide the model to intentionally make errors in
  > summaries. These errors are unnatural and do not fit with our goal of detecting
  > true LLM generation errors.

  The quote speaks of summaries, but the QA part of HaluEval was made in a similar
  way, so I treat the warning as relevant to this project.
- **On splitting evidence:** Appendix E.2, PDF page 21, about running SummaC-ZS:
  > we do not use the authors' default setting of splitting the document Di into
  > sentences and instead choose paragraph-level segmentation, as most datapoints in
  > LLM-AGGREFACT require reasoning across multiple sentences. We find this change
  > not only improves the overall performance but also accelerates inference speed.
- **Candidate test for Phase 3 (OPTIONAL):** the 355M MiniCheck against a small
  general NLI model. Only after my three favourites are done, on a small
  sample, or on Kaggle if the laptop is too slow.

## 5. The Illusion of Progress (Janiak et al., 2025, preprint)
- **Link:** https://arxiv.org/abs/2508.08285 (version 2, 13 Aug 2025). The arXiv
  page says "Preprint, under review".
- **Covered:** full text and appendices, on 2026-12-24. Figures were not seen. That
  includes Figure 6, the HaluEval length chart, which could not be opened as an image.
- **Problem:** are hallucination detectors really good, or does the way they are
  scored flatter them?
- **Idea:** re-score known detectors with labels closer to human judgment, and
  compare them with simple answer length.
- **Reported result:** some detectors drop by up to 45.9% in AUROC when labels come
  from an LLM judge instead of word overlap (Table 2). Length alone reached a mean
  AUROC of 0.671 (Llama) and 0.693 (Mistral), against 0.773 and 0.732 for Semantic
  Entropy (Table 6, few-shot setting).
- **About HaluEval:** Section 6.1, PDF page 7, says hallucinated answers tend to be
  longer, and that this "extends to the HaluEval dataset (Figure 6 in Appendix J)".
  Appendix J is on PDF page 14. No length-only detection score is reported for
  HaluEval, so I measure it myself.
- **Cost for this project:** almost none for the length model. The other detectors need
  several answers or internal values from 7B to 8B models, so I do not rerun them.
- **Limits stated by the authors:** few models and datasets, long answers can be
  correct, and the LLM judge has its own biases (Limitations section).
- **Other limits:**
  - Its detectors do not compare the answer with given evidence, so this is a
    different task from mine.
  - The text contradicts itself. The abstract and Table 1 give word overlap high
    recall and low precision (0.957 and 0.401), but Section 4 says "high precision".
    I rely on the table.
- **What it means for this project:** length can be a signal in naturally generated answers
  too, so it is not only a HaluEval accident. It is still not proof that an answer
  is unsupported.
