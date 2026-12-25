# Glossary

One simple sentence per term.

## The task
- **Evidence:** the text I trust and compare the answer with.
- **Hallucination:** an answer that contradicts the evidence or adds something it does not say.
- **Label:** the correct category of an example, here 0 for a right answer and 1 for a hallucinated one.

## The data
- **Record:** one HaluEval entry with a question, its evidence, a right answer and a hallucinated answer.
- **Training set:** the examples a model learns from.
- **Validation set:** the examples I use to choose settings such as the threshold.
- **Test set:** the examples I use only once, at the end, for the final score.
- **Data leakage:** when information from the validation or test set slips into training and makes scores look too good.
- **Shortcut:** a clue, such as answer length, that predicts the label without doing the real task.
- **Similar-length subset:** the records whose two answers have about the same length, so length should not reveal the label.
- **Grouped split:** a split that keeps related records, such as those sharing evidence, on the same side.
- **Stratified split:** a split that gives each part a fair share of a rare kind of record.
- **Benchmark:** a shared dataset and scoring method used to compare models fairly.
- **Premise:** in NLI, the text I trust, which is the evidence here.
- **Hypothesis (in NLI):** the text being checked against the premise, which is the answer here.
- **Annotation artifact:** an accidental clue left in the data by the way its examples were written.
- **Synthetic data:** examples written by a model or a program instead of collected from real use.
- **Equal-copying subset:** the records where both answers, or neither, are copied from the evidence, so copying cannot reveal the label.

## The models
- **Parameters:** the internal numbers a model learns, where more of them means more memory and slower runs.
- **Answer-only model:** a model that sees the answer but not the evidence, used to test for clues in the wording.
- **LLM (large language model):** a model trained on huge amounts of text that can write answers, such as ChatGPT.
- **Length-only model:** a model that sees only how long the answer is, used to test whether length is a shortcut.
- **Baseline:** a simple method that better methods must beat.
- **Diagnostic test:** a test that checks why a model scores well, not just how well.
- **TF-IDF:** a way to turn text into numbers by counting words and giving rare words more weight.
- **Logistic regression:** a simple model that gives each clue a weight and adds them up to get a probability.
- **Not-copied rule:** a rule that flags an answer when it is not found word for word in the evidence.
- **NLI (natural language inference):** the task of deciding whether one text supports, contradicts or does not settle another.
- **Entailment:** the NLI result meaning the evidence supports the answer.
- **Contradiction:** the NLI result meaning the evidence conflicts with the answer.
- **Neutral:** the NLI result meaning the evidence does not settle the answer.
- **Cross-encoder:** a model that reads two texts together and gives a score for the pair.
- **Pretrained model:** a model that someone else has already trained on a lot of text.
- **Fine-tuning:** training a pretrained model further on my own data.
- **Granularity:** the size of the text pieces I give the model, such as one sentence or the whole evidence.
- **Zero-shot:** using a pretrained model on a new task without training it on that task.
- **Sentence by sentence:** checking the answer against each evidence sentence alone and keeping the best support.
- **Wrong-evidence test:** giving the model another question's evidence to see whether its score really depends on the evidence.

## The metrics
- **Balanced accuracy:** the average of the accuracy on good answers and on hallucinated ones, where 50% means no skill.
- **Accuracy:** the share of all answers, good and hallucinated, that the model labels correctly.
- **No-skill level:** the score you can get without looking at the answers, for example by flagging everything.
- **Precision:** of the answers I flagged, the share that are really hallucinated.
- **Recall:** of the answers that are really hallucinated, the share I flagged.
- **F1:** one number that is high only when both precision and recall are high.
- **False alarm:** a good answer that I flagged by mistake.
- **Threshold:** the score at which I start flagging an answer for human review.
- **AUROC:** the chance that a random hallucinated answer gets a higher score than a random good one, where 0.5 means no skill.
- **Bootstrap:** re-drawing the examples many times at random to see how much a score could move by chance.
- **95% interval:** the range that holds the middle 95% of those re-drawn scores.
- **Paired comparison:** comparing two models on the same re-drawn examples, so that only their difference varies.

- **Review cost:** false alarms plus 10 times the misses, where lower is better.

## Version 2
- **Hard case:** a record with a hallucinated answer copied from the evidence, or with a right answer that is just "yes" or "no".
- **Template:** a fixed sentence with gaps, filled with the question and the answer before NLI reads it.
- **Combined model:** a small model that learns how much to trust the scores of other models.
- **MiniCheck:** a 770M-parameter model made to check whether a text supports a claim.
- **Balanced AUROC:** the average of the AUROC where "yes" is right and the AUROC where "no" is right, so preferring one word gives no advantage.
- **Out-of-fold score:** a score for a training record from a model that never saw that record.

## Repeatability
- **Seed:** a number that makes random choices come out the same each time.
