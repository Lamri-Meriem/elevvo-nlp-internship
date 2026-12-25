# Phase 4: Data

## What I did
Pinned the dataset version, inspected real records, looked for duplicates and shortcuts,
fixed the similar-length definition, then built and tested the split. No model was
run.

## The data
- HaluEval QA: 10,000 records, each with a question, evidence, a right answer (0)
  and a hallucinated answer (1). No blank fields.
- There is no column for the hallucination type, so I do not guess types.
- The longest evidence is 256 words. Whether it fits a model's input limit will be
  checked with that model's own tokenizer.

## What I found
| Check | Result |
|---|---|
| Repeated questions | None |
| Records sharing their full evidence | 127 |
| Records sharing an evidence sentence of 6+ words | 2,182 |
| Median answer length | 2 words right, 9 words hallucinated |
| Answers ending with a full stop | 1.2% right, 95.1% hallucinated |
| Rule "over 3 words" | 92.7% F1 without evidence |
| Rule "ends with a full stop" | 96.9% F1 without evidence |
| Damaged text (empty `""` in the evidence) | 186 records, kept |

Some labels look debatable. In record 4684 the evidence supports the answer that is
labelled hallucinated.

## What I decided
Full reasons are in docs/decisions.md, decisions 3 to 7.
- **Similar length:** word counts differ by at most 1. Same count is secondary.
- **Full stop:** main results keep the original answers. The similar-length
  evaluation is also reported with the final full stop removed from both classes.
- **Split:** validation is matched to test on shared evidence and damaged text. This
  leaves a 0.09-word gap in hallucinated answer length, which I accepted.

## The split
| | Train | Validation | Test |
|---|---|---|---|
| Records | 6,002 | 1,999 | 1,999 |
| Similar-length records | 352 | 116 | 116 |
| Shared evidence | 29.1% | 11.0% | 11.0% |
| Damaged text | 1.53% | 2.35% | 2.35% |

- Records that share a question, evidence or an evidence sentence stay together.
- The 5,005 records explored, including six inspected one by one, are not in test.
- All 22 pytest checks pass. They cover leakage, labels, the length subsets, the
  full-stop removal, the validation matching and repeatability.

## Limits
- The similar-length subset is small: about 9 points of worst-case 95% margin on
  recall. I will always show it and not claim a winner on small gaps.
- Training has more shared evidence than validation and test, because the records
  barred from test and not needed in validation end up there.
- Some shortcut figures came from the full data, before the split existed. From now
  on, rules and thresholds are chosen without the test set.
- Removing the full stop does not remove other style clues.
- **Still open:** I have not measured how many questions need two evidence
  sentences. This must be checked before the sentence-by-sentence test.

## What I learned
- A very high score is possible here without reading the evidence, so a high score
  alone does not show that a model detects hallucinations.
- Similar length does not mean similar style. The full-stop rule still reaches
  73.1% balanced accuracy on the similar-length records explored.
- Barring records from test protects it, but made it differ from validation until I
  matched the two.
