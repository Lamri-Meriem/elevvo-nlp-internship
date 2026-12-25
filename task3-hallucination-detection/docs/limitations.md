# Limitations for the final report

Collected as I go. Phase 8 copies these into reports/final.md.

## 1. HaluEval errors were made on purpose
**What the source says.** The MiniCheck authors left HaluEval out of their
benchmark (Tang et al., EMNLP 2024, https://arxiv.org/abs/2404.10774, version 2,
Appendix C.3, PDF page 19):

> We excluded HALUEVAL (Li et al., 2023) and SUMMEDITS (Laban et al., 2023) from
> our benchmark since they are synthetic, with errors in summaries generated via
> instruction prompts that guide the model to intentionally make errors in
> summaries. These errors are unnatural and do not fit with our goal of detecting
> true LLM generation errors.

**What the source does not say.** The authors were talking about errors in
**summaries**. They did not make this claim about the question-answering part.

**My own reasoning.** I apply the warning to QA because HaluEval's QA answers
were also made by instructing ChatGPT to write false answers (Li et al., 2023,
https://arxiv.org/abs/2305.11747, Section 2.1 and Table 2, PDF page 3).

**What it means for my results.** A good score on HaluEval QA does not show that a
detector catches the mistakes language models make in real use.
