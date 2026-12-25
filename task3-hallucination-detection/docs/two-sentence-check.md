# How many questions need two evidence sentences?

**A quick automated check on 2026-12-24, not manually verified.**

**Method:** 40 random training records (seed 42), with their full text. A record counts as
"two or more" when no single sentence gives the right answer and also links it to
what the question asks. When one sentence was enough and the other only added a
detail, it counts as "one".

| Verdict | Records | Share |
|---|---|---|
| Needs two or more sentences | 29 | 72.5% (95% interval 57% to 84%) |
| One sentence is enough | 11 | 27.5% |

- **Two or more:** 2960, 6504, 380, 3581, 9707, 1918, 1444, 261, 2747, 547, 8787,
  4380, 656, 4429, 8877, 1228, 9090, 4619, 6651, 3125, 9588, 5323, 6242, 9367, 6817,
  2080, 3911, 136, 6353
- **One is enough:** 1338, 5984, 3683, 540, 273, 6174, 8489, 8133, 4452, 7988, 4590

**Example of two:** record 4429 asks for the county of 87 Hull Street. One sentence
says the house is in Beverly, the other says Beverly is in Essex County.

**Example of one:** record 1338 is answered by one sentence that names both authors of
The Threepenny Opera.

**Evidence length:** evidence in training has 2.4 sentences on average (median 2).

**Limits:** 40 records is a small sample, some cases were close calls, and the
verdicts came from a language model.
