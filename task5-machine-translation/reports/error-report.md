# Error report: English to French, Global Voices

Main model: opus-mt-en-fr. Second model: opus-mt-tc-big-en-fr. Same 2,887 sentences for both.

The labels were made automatically during an unattended run. **No person has checked them yet.**

## 1. The main points

1. **The main model writes good French, but often translates word for word.** In 100 random sentences, 57 have an error and 25 have a serious one. For the second model, it is 48 and 21.
2. **The second model cannot write `@`, `#` and many foreign letters.** They are not in its vocabulary. "São Paulo" becomes "So Paulo". It also misses some French capitals: "Être enseignant" becomes "tre enseignant".
3. **The main model loses quotation marks.** In 195 of 252 sentences with a quotation, all of them are gone, so the reader cannot see who is speaking. The model does not know the curly quotes `“ ”`. With simple quotes in the source, only 10 sentences lose them.
4. **Both models sometimes drop a whole sentence** when the source has two or more.
5. **The total BLEU and chrF do not show which errors happen,** and the score of one sentence is not reliable.

## 2. How the errors were counted

| Method | Sentences | What it is good for |
|---|---|---|
| First reading, with the model names hidden | 100, drawn at random | How frequent each error type is |
| 14 automatic checks | All 2,887 | Regular errors, and rare ones |
| Reading a part of the flags | At most 20 per check and model | How many flags are real errors |

The checks were also run on the human translations. They raise flags there too, so **a flag is not an error**.

**Serious** means that the meaning is wrong or lost, or that a name is damaged ("Medelln"). **Small** means that the reader still understands, for example a missing `@`.

## 3. Error types in 100 random sentences

One sentence can have several types. The last column compares the two models on the same sentences.

| Type | Main | Second | Only main / only second | p-value |
|---|---|---|---|---|
| Meaning | 27 | 17 | 12 / 2 | 0.013 |
| Omission | 12 | 8 | 8 / 4 | 0.39 |
| Terminology | 8 | 7 | 2 / 1 | 1.00 |
| Named entity | 7 | 14 | 3 / 10 | 0.09 |
| Grammar | 7 | 6 | 4 / 3 | 1.00 |
| Word order | 4 | 1 | 3 / 0 | 0.25 |
| Left in English | 4 | 3 | 2 / 1 | 1.00 |
| Negation | 1 | 0 | 1 / 0 | 1.00 |
| **Any error** | **57** | **48** | 16 / 7 | 0.09 |
| **Serious error** | **25** | **21** | 11 / 7 | 0.48 |

If a dropped letter counts as small, the second model has 16 serious errors instead of 21.

With 100 sentences, most of these differences are too small to be sure. "Meaning" is the clearest one, but I tested ten lines, so it is a hint and not a proof.

## 4. The errors that repeat

### Seen in the 100 sentences

| Pattern | Main | Second | Examples |
|---|---|---|---|
| Word for word | 12 | 7 | "spread the word" → "répandre le mot" · "lightning raid" → "opérations de foudre" |
| Wrong sense of a word | 9 | 7 | "pool of photos" → "piscine de photos" · "settlement" → "règlement" |
| Quotes or brackets dropped | 7 | 0 | See below |
| Sentence structure lost | 7 | 4 | "woulnd't alter" (typo in the source) → "n'avait pas modifié" |
| Agreement or small grammar | 6 | 5 | "ces monstres qui l'a violée" |
| Fixed term missed | 5 | 4 | "Central African Francs" → "francs centrafricains" |
| English word left | 4 | 3 | "poky" · "line-up" |
| Foreign letters dropped | 0 | 6 | "Medellín" → "Medelln" |
| `@` or `#` dropped | 0 | 5 | "@kapsology" → "kapsology" |
| Language tag dropped or changed | 1 | 4 | "[fr]" → "[en]" (main) · "[es]" gone (second) |
| Title translated | 3 | 1 | "Repeating Islands" (a blog) → "les îles répétitives" |

### Counted on all sentences

These counts were made after the scores were known.

| Pattern | Sentences where it can happen | Main | Second | Human reference |
|---|---|---|---|---|
| All quotation marks lost | 252 | **195** | 8 | 19 |
| `@`, `#` or a foreign letter lost | 203 | 0 | **157** | 2 |
| Language tag such as `[es]` changed into another language | 120 | **14** | 1 | 0 |
| Language tag gone | 120 | 19 | 63 | 63 |
| First letter of a French word lost | 2,887 | 0 | **5** | 0 |
| Runaway output: the same signs again and again | 2,887 | **4** | 0 | not counted |

- **Language tags.** The main model changes "[fr]" into "[en]" for example, so the reader gets wrong information. A missing tag is not an error: the human translators leave it out as often as the second model.
- **First letters.** The second model has no `Ç` and no `Ê`: "Ça fait partie du processus" would be right, but it writes "a fait partie du processus".
- **203 or 174 sentences?** 203 have a sign or a name with any special letter. In 174 of all sentences, the source has a character that the second model really cannot write.
- **Runaway output.** The worst one is "Commenter" followed by dashes, 3,847 characters in total.

## 5. Each error type of the brief

"Flags" are the sentences found by the automatic checks. "Real" is how many were real errors among those I read.

| Check | Sentences checked | Main: flags | Main: real | Second: flags | Second: real | Human reference: flags |
|---|---|---|---|---|---|---|
| Name changed | 1,262 | 98 | 11 of 20 | 113 | 13 of 20 | – |
| @name, #tag or link changed | 126 | 12 | 10 of 12 | 124 | 20 of 20 | 17 |
| Number changed | 410 | 7 | 3 of 7 | 4 | 3 of 4 | 2 |
| Negation lost | 497 | 13 | 4 of 13 | 10 | 0 of 10 | 36 |
| Negation added | 1,220 | 2 | 0 of 2 | 3 | 1 of 3 | 15 |
| Unusual term | 371 | 9 | 2 of 9 | 7 | 3 of 7 | 42 |
| Other word order than the reference | 2,887 | 90 | 0 of 20 | 75 | 2 of 20 | – |
| Sentence missing | 146 | 7 | 5 of 7 | 10 | 9 of 10 | 15 |
| English words left | 2,887 | 9 | 3 of 9 | 6 | 0 of 6 | 6 |
| Meaning far from the source | 2,887 | 2 | 2 of 2 | 0 | – | 0 |

"–" for the human reference: these checks use it as the correct answer, so it can never be flagged.

**Named entities.** The two models fail in different ways.
- The main model translates names that should stay: the blog "Hungarian Spectrum" becomes "spectre hongrois", "@KermlinRussia" becomes "@KermlinRussie".
- The second model breaks the spelling: "Sebastián Piñera" → "Sebastin Piera".

**Negation.** Rare, but very serious when it happens.
- Main: "its never bad to prepare" → "c'est toujours **mal** de se préparer".
- Second: "Lawyers **Back** Candidates" → "les avocats **ne peuvent pas soutenir** les candidats".

**Terminology.** Common Global Voices words are fine in both models: "blogger", "netizen", "hashtag". The errors are on rarer words: "demonstrator" → "démonstrateur" (main), "basket weavers" → "tisserands de paniers" (both).

**Missing sentences.** "She believes little words will do. She published Karim's address…": the second model drops the first sentence. The check does not see most dialogues, so the real number is higher.

**Word order.** Few errors. The French is usually in a normal order, only different from the reference. When it fails, a word goes to the wrong noun: "the unfortunate rape victim" → "la victime de viol malheureux" (main).

**Meaning.** The most frequent type. One word is taken in its most common sense: "relief drive" → "entraînement de soulagement" (main), "graphic" (shocking) → "graphique" (both).

## 6. What automatic metrics do not see

![Metric limits](figures/metric_limits.png)

*Good and bad translations overlap: the score of one sentence does not tell if it is safe to use.*

**1. A serious error can cost very little.** In the first reading, translations of the main model without any error have a median chrF of 68.1. Those with a serious error have 54.9, but one of them reaches 90.7.

| English | Translation | chrF |
|---|---|---|
| "…as for instance this group **in Naueti**" (a language) | "…comme par exemple ce groupe **à Naueti**" (a place) | 90.7 |

**2. A good translation can score badly.** There is only one reference, and the translator chose other words.

| Translation | Reference | chrF |
|---|---|---|
| "En bref, il provoque la maladie des radiations." | "Pour faire court, elle est responsable du mal des rayons." | 19.7 |

**3. The style of quotes can hide a real difference.** The second model writes `’` in 769 sentences, and the references almost always write `'`. With one apostrophe on both sides, the gap between the models goes from 0.4 to 1.8 BLEU points. With one style for quotes and dashes too, it is 2.4. A reader sees no error in any of this.

**4. The average hides regular errors.** Sentences with `@`, `#` or a foreign letter are only 174 of 2,887. There, the second model is 4.7 BLEU points *worse*. On the others it is 2.9 points better. The total only shows "better".

**5. The scores do not say what is wrong.** The same loss can be a synonym, a missing sentence or a reversed meaning.

**6. The scores cannot show memory.** Many of these sentences are in OPUS, the source of the training data. A high score can come partly from sentences already seen.

**So:** BLEU and chrF are useful to compare two systems on the same sentences, with the same settings. They cannot tell if one translation is correct.

## 7. Limits of this report

- The labels are one automatic first reading, not checked by a person. An independent review, also automatic, disagreed with a label in 4 of 20 sentences.
- The 100 sentences were read without the name of the model, but a missing `@`, `ã` or quotation mark can show it. The flags were read with the name visible, after the scores.
- At most 20 flags per check were read, so "real" is only an estimate for the larger ones.
- 30 other translations are ready to be judged by a person.

---

*Sentences: Parallel Global Voices (English-French), from [Global Voices](https://globalvoices.org), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). A sample was taken, and machine translations and error notes were added.*
