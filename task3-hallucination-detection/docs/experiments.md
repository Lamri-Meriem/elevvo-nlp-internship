# Experiments

Each entry: hypothesis (written before the run), setup, result, conclusion.

## Wrong-evidence test (chosen in Phase 3, run in Phase 6)
- **Source:** adapted from Gururangan et al. 2018, see docs/papers.md.
- **My hypothesis (2026-12-24, before any run):** when NLI gets evidence from
  another question, scores change mostly for right answers.
- **Reasoning:** with `score = 1 - entailment`, a right answer loses its support,
  so its score should rise. A hallucinated answer had little support to lose, so
  its score should already be high and stay high.
- **What would count against it:** right answers barely change (NLI may be ignoring
  the evidence), or hallucinated answers change a lot (NLI may have wrongly
  treated them as supported by the real evidence).
- **Setup notes:** report right and hallucinated answers separately. Save all three
  NLI outputs, because a hallucinated answer can move from contradiction to
  neutral without changing the score. Take the wrong evidence from the same split
  and from a record that does not share the evidence.
- **Result (validation, 1,999 records):**

| | Right answers | Hallucinated answers |
|---|---|---|
| Average score, real evidence | 0.75 | 0.79 |
| Average score, wrong evidence | 0.99 | 0.97 |
| Average change | +0.25 [0.23, 0.26] | +0.18 [0.17, 0.20] |
| Entailment is the top output, real then wrong evidence | 25% then 0.5% | 22% then 3% |

  Right answers change more, by 0.06 [0.04, 0.08].
- **Conclusion:** partly supported. Right answers do change more, but only a little.
  Hallucinated answers also change a lot, which the hypothesis listed as evidence
  against it: with the real evidence, NLI had wrongly treated many as supported.
  NLI does read the evidence. Its problem is judging these answers, not ignoring the
  evidence.
- **Limit:** swapped evidence is usually about another topic, so this is an easy test.
- **Problem during the run:** the scores were saved, then the program crashed while
  saving the summary (a number type that JSON does not accept). It was fixed, tested,
  and the summary was rebuilt from the saved scores.

## Sentence-by-sentence NLI against whole evidence (chosen in Phase 3, run in Phase 6)
- **Source:** adapted from SummaC, Laban et al. 2021, see docs/papers.md.
- **My hypothesis, not a result (2026-12-24, before any run):** reading one
  sentence at a time may do worse than reading the whole evidence here.
- **Reasoning:** many questions may need two sentences together, so correct answers
  could look unsupported and be flagged by mistake.
- **Assumption:** 29 of 40 training records need two or more sentences, in a quick automated
  check that was not manually verified (docs/two-sentence-check.md).
- **Related evidence, on other data:** the MiniCheck authors also found that larger
  blocks beat single sentences for SummaC-ZS (docs/papers.md, paper 4). This
  makes the hypothesis more plausible but does not test it on HaluEval.
- **What would support it:** more false alarms on right answers with the
  sentence-by-sentence version, mostly when two sentences are needed.
- **What would count against it:** the sentence-by-sentence version does as well or
  better, including on those questions.
- **Setup notes:** small validation sample first, same NLI model for both versions,
  threshold chosen separately for each, and runtime recorded.
- **Result (validation):**

| AUROC | Whole evidence | Sentence by sentence | Difference |
|---|---|---|---|
| 300-record sample, all lengths | 0.65 | 0.51 | -0.14 [-0.17, -0.11] |
| All 1,999 records | 0.62 | 0.47 | -0.15 [-0.16, -0.14] |
| 116 similar-length, no full stop | 0.71 | 0.59 | -0.12 [-0.17, -0.07] |

  To catch 90% of hallucinated answers, whole evidence flags 93% of right answers and
  sentence by sentence flags 99%. It also took 32 minutes instead of 19.
- **Conclusion:** supported. The average score of right answers rises when evidence is
  split (0.77 to 0.91 with two sentences, 0.69 to 0.95 with four or more), so right
  answers lose their support. Hallucinated answers barely change (0.79 to 0.77, and
  0.77 to 0.72).
- **Not tested:** whether the extra false alarms come mostly from questions that need
  two sentences. The two-sentence check covers training records, not validation. The
  numbers above only show that the damage grows with the number of sentences.

## Baselines (Phase 5, run on validation)
- **Hypotheses (2026-12-24, before any run):**
  - The length-only model and the full-stop rule will do very well on full
    validation, because Phase 4 already showed these shortcuts. This is a failure of
    the data, not a success of the rules.
  - Length-only will fall to about chance on the similar-length records.
  - The full-stop rule will fall to exactly chance once the full stop is removed.
  - TF-IDF similarity, which only measures word overlap with the evidence, will beat
    chance but not the shortcuts.
- **Result:** AUROC on all validation records, then on similar-length records without
  the final full stop: length-only 0.97 and 0.56, full-stop rule 0.97 and 0.50,
  TF-IDF similarity 0.41 and 0.75, TF-IDF classifier 0.99 and 0.90.
- **Conclusion:** the first three hypotheses held. The fourth was wrong on the full
  data: TF-IDF similarity did worse than chance, because long hallucinated answers
  repeat many evidence words.
- **Found by investigating, with no hypothesis beforehand:** right answers are nearly
  always copied word for word from the evidence. The not-copied rule gets 0.97 and
  0.94.

## NLI on the whole evidence (Phase 6, run on validation)
- **Hypotheses (2026-12-24, before any NLI score existed):**
  - Putting the question before the answer will beat the answer alone, because most
    answers are too short to be a statement.
  - NLI will beat chance on both views, but will not beat the not-copied rule or the
    TF-IDF classifier, because this data rewards word matching.
- **How the input is chosen:** higher AUROC on all validation records, original
  answers. If the 95% interval of the difference includes 0, the simpler answer-only
  input wins.
- **Result (validation, AUROC):**

| Input | All 1,999 records | 116 similar-length, no full stop |
|---|---|---|
| Answer alone | 0.46 [0.44, 0.47] | 0.58 [0.53, 0.63] |
| Question, then answer | 0.62 [0.60, 0.64] | 0.71 [0.66, 0.76] |
| Difference | 0.17 [0.15, 0.18] | 0.13 [0.07, 0.18] |

- **Conclusion:** the first hypothesis held, so question and answer is the input used.
  The second held for that input: it beats chance on both views and stays far below the
  not-copied rule and the TF-IDF classifier. The answer-only input is below chance on
  all records.

## Answer-only TF-IDF (Phase 6, run on validation)
- **Source:** adapted from Gururangan et al. 2018, see docs/papers.md.
- **Hypothesis (2026-12-24, before the run):** it will score nearly
  as well as the TF-IDF classifier on all records, and stay above chance on
  similar-length records, because hallucinated answers are written as sentences.
- **Result (validation, AUROC):** 0.97 on all records, against 0.99 with the evidence.
  On similar-length records without the full stop, 0.61 [0.56, 0.65] against 0.90.
  Evidence adds 0.02 [0.02, 0.03] on all records and 0.29 [0.23, 0.35] on
  similar-length ones.
- **Conclusion:** supported. On all records, the wording of the answer gives almost
  everything away. Evidence only matters once length and the full stop are controlled.

## Equal-copying subset (Phase 6)
- **Definition:** docs/decisions.md, decision 12, committed before any NLI result was
  seen. No hypothesis was logged, only the warnings in that decision.
- **Result (138 records, AUROC):**

| Model | Equal copying | Neither copied (119) |
|---|---|---|
| TF-IDF, answer only | 0.99 [0.98, 1.00] | 1.00 |
| Length only | 0.98 [0.96, 0.99] | 1.00 |
| Full-stop rule | 0.95 [0.91, 0.97] | 1.00 |
| TF-IDF classifier | 0.88 [0.83, 0.93] | 0.96 |
| NLI, whole evidence | 0.51 [0.45, 0.56] | 0.51 |
| Not-copied rule | 0.50 | 0.50 |
| NLI, sentence by sentence | 0.42 [0.36, 0.49] | 0.42 |
| NLI, answer alone | 0.32 [0.26, 0.38] | 0.30 |
| TF-IDF similarity | 0.10 [0.07, 0.14] | 0.04 |

- **Both copied (19 records):** too small, no conclusion.
- **Conclusion:** without copying, no model shows that it checks the evidence. The
  best ones never see it: they spot short "yes" and "no" answers. NLI is at chance and
  0.47 [0.41, 0.53] below length-only.
