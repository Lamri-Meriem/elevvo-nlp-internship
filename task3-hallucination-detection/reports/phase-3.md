# Phase 3: Choose

## What I did
Compared four candidate tests by the question each answers, its weakness and its
expected cost. I chose three. Nothing was run.

## What I chose
| Order | Test | Question it answers | Main weakness |
|---|---|---|---|
| A | Answer-only TF-IDF | Can the label be guessed without the evidence? | Finds clues but does not remove them |
| B | Wrong-evidence NLI | Does NLI really use the evidence? | Swapped evidence is often off-topic, so it may be easy to pass |
| C | Sentence-by-sentence NLI | Does smaller text help or hurt? | May miss answers that need two sentences |

MiniCheck (355M) stays optional. If time gets short, C is dropped first.

Still in the plan: TF-IDF against NLI (required), the length-only model and the
similar-length evaluation.

## Why
A and B check whether a good score can be trusted. C tests my hypothesis
that single sentences may do worse. The full reasons are in docs/decisions.md.

## What I learned
- A model gives a score. A diagnostic test checks why the score is good.
- A and B look at different things: A at clues in the answers, B at whether NLI
  uses the evidence.
- Costs are estimates from counting NLI runs. Nothing has been timed yet.
