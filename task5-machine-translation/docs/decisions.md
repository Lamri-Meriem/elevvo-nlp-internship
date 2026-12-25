# Decisions

All of these were **chosen during an unattended run, to review**, except where the brief is named. Decisions 1 to 13 were
written before any translation was scored.

| # | Decision | Alternatives | Reason | Status |
|---|---|---|---|---|
| 1 | Main metrics: corpus BLEU and chrF with the default settings of SacreBLEU (from the brief). | Other settings | Default scores can be compared and repeated. The signatures are saved. | To review |
| 2 | Sample: 3,000 random pairs for the evaluation and 200 other pairs, the pilot, for writing the code. Seed 42. | The whole corpus; a few hundred pairs | Enough for intervals of about one BLEU point, and only minutes of GPU. | To review |
| 3 | Rows removed before sampling: repeated English or French (the first copy stays), under 5 or over 80 English words, and text that the language detector is at least 90% sure is in another language. | Keep everything | Repeated lines are site notices such as "Used with permission". Very short lines are titles and labels. | To review |
| 4 | Badly aligned pairs are found with LaBSE, a model that compares the meaning of sentences in different languages. The cutoff comes from the pilot: a pair is "badly aligned" if it is not more similar than 99% of the pairs made with the French of the next row. | Remove them by hand; keep them all | A wrong reference cannot judge a translation. The cutoff uses no translation and no score. | To review |
| 5 | The main score uses the pairs that pass the alignment check. The score on all 3,000 is given next to it. | Only one of the two | The filter may prefer literal references, so both must be visible. | To review |
| 6 | Second model: opus-mt-tc-big-en-fr. | NLLB-200 600M, M2M100 | Same project, same source of training data (OPUS), but newer and bigger. A model from another family would change more things at once. NLLB also has a non-commercial licence, and its paper lists GlobalVoices in its training data. | To review |
| 7 | Both models use their default beam size (4) and the same limit of 256 new tokens. Nothing is tuned. | Tune the beam size | The task is an evaluation. | To review |
| 8 | 95% intervals: 1,000 resamples of the sentences. The two models are compared on the same resamples. | SacreBLEU's own option | Same method, but it also gives the interval of the difference. | To review |
| 9 | An extra score after giving quotes, apostrophes, dashes and spaces one style on both sides. | Only the default score | Global Voices mixes ’ and '. This shows how much of the score is typography. It never replaces the main score. | To review |
| 10 | Two controls: the English source copied as it is, and the references in the wrong order. | None | The first shows what names and numbers alone can give. The second must be close to zero. | To review |
| 11 | Error counts, part 1: twelve automatic checks on all scored pairs, for both models **and for the human reference**. | Only read examples | A check can be wrong. The rate on the reference shows how often it complains about a normal translation. | To review |
| 12 | Error counts, part 2: 100 random pairs are read, both models, without knowing which model wrote which text. | Read only the worst scores | The worst scores show the worst references. A random sample gives real rates. | To review |
| 13 | A pattern is called "systematic" if it appears in at least 3 of the 100 read pairs, or if a check finds clearly more than on the reference. | No rule | Fixed before reading, so that single mistakes are not presented as patterns. | To review |
