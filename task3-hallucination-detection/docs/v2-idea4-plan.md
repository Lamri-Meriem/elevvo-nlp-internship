# Version 2, idea 4: a stronger checker (MiniCheck)

**Status (2026-12-24): written and committed before any MiniCheck score exists.**

**This idea came after ideas 1 to 3.** I already knew their validation results, and that no
model beat guessing on the short yes/no check. So this is a follow-up, not one of the ideas
planned from the start.

## The question
Does a stronger model beat guessing on the hard cases where simple clues fail?
- **Copied:** wrong answers copied word for word from the evidence.
- **Short yes/no check:** both answers are cut to one word, "yes" or "no".

**My hypothesis:** it beats guessing on the hard cases, but the not-copied rule still wins on
all records.

## The model
- **MiniCheck-Flan-T5-Large** (770M parameters, MIT licence), used as it is, without training
  or tuning. Model version `96eafd01cee2d16cf81aaa2fb226b14f422a37b3`.
- **Official code**, version `b58b9fa69acbd1015ec970fa65dd752413a053d2` of
  https://github.com/Liyan06/MiniCheck, with its default settings.
- **Official input:** `predict: ` + evidence + `</s>` + claim. The model gives the probability that
  the evidence supports the claim. My score is 1 minus this probability.
- **Claim:** the full sentence from idea 2: `The answer to the question "{question}" is
  "{answer}".` No other wording is tried.

## The data
| Set | Records | Copied | Short yes/no |
|---|---|---|---|
| Validation, all | 1,999 | 19 | 49 |
| Training, hard cases only | 323 | 35 | 137 |

- That makes 5,016 claims: 3,998 + 646 + 98 + 274.
- **Validation and training are always reported separately.**
- MiniCheck was not trained on my records, so it can be scored on both.
- For TF-IDF on training records, only scores from models that never saw that record or its
  linked records are used.
- **Uploaded to a private Kaggle dataset:** row numbers, evidence and claims. No labels are
  uploaded. The new test set is not uploaded and not used.

## The success rule
"Clearly" means that the whole 95% interval is on the good side. Intervals use 1,000 re-draws
of linked groups, as before.

**Beating guessing** is judged separately for copied and for short yes/no. It needs both:
1. On the training hard cases, the larger set, the score is **clearly above 0.5**.
2. On validation, the score is also above 0.5. Its interval is shown but does not decide,
   because the set is too small.

| Check | Score used |
|---|---|
| Copied | AUROC |
| Short yes/no | Balanced AUROC: the average of the AUROC where "yes" is right and the AUROC where "no" is right |

**Why balanced:** in training, "no" is the right answer in 81 of the 137 records. A model that simply
prefers "no" would get more than 0.5 without reading anything. With the balanced score it gets
exactly 0.5.

- **Idea 4 succeeds** only if both checks beat guessing. If one does, I say which one.
- **On all validation records:** MiniCheck gets the 90% precision threshold, then its review cost is
  compared with the not-copied rule. My hypothesis is supported here if MiniCheck's cost is
  clearly higher.
- **For information only:** the small NLI model, TF-IDF, length only and the not-copied rule on
  the same records, the normal AUROC, and the review cost with 5 and 20.
- Whatever the result, the rule, the wording and the model do not change afterwards.

## Checks before the full run
1. **Same scores on Kaggle and on my laptop.** The small NLI model scores 200 random validation
   answers on Kaggle (seed 42). They match if the average difference is at most 0.001 and the
   largest is at most 0.01.
2. **MiniCheck works as its authors say.** On the example in its model card, the scores must be
   within 0.01 of the published ones (0.981 and 0.007).
3. **Speed.** MiniCheck scores 100 random claims (seed 42). Only the time and valid values are
   checked. No metric is computed.

**If all three pass and all steps need less than 4 GPU hours, the full run starts.** Otherwise I
stop. The metrics are computed on my laptop.

## Limits, written before any score
- **MiniCheck may have seen some of the evidence.** It was trained on ANLI, and ANLI's first two
  rounds took passages from the HotpotQA training set (https://arxiv.org/abs/1910.14599).
  HaluEval's QA part is also built from HotpotQA (https://arxiv.org/abs/2305.11747). It has not
  seen HaluEval's wrong answers in ANLI, but some passages may be familiar. I cannot measure how
  many.
- **Beating 0.5 on copied cases does not prove understanding.** Length alone already reaches 0.66
  on the 54 copied cases, so length is shown next to it. The short yes/no check is the
  cleaner test.
- **The copied sets are small** (35 and 19 records), so a weak skill can be missed.
- The short yes/no answers were cut by me, and the labels were not checked by hand.
- The authors evaluated MiniCheck on real model mistakes, not on mistakes made on purpose, as in
  HaluEval.
