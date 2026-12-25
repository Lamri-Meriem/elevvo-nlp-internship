"""Summaries made of sentences of the article: first 3, random 3, TextRank and the oracle."""
import zlib
from collections import Counter
from functools import lru_cache

import numpy as np

STOP = set("""a about after again all also am an and any are as at be because been before being both but by can could did do does
down during each few for from further had has have he her here him his how i if in into is it its just me more most my no nor not
now of off on once only or other our out over own said same say says she so some such than that the their them then there these
they this those through to too under until up very was we were what when where which while who whom why will with would you
your""".split())


@lru_cache(maxsize=200_000)
def stem(word):
    return stemmer().stem(word)


@lru_cache(maxsize=1)
def stemmer():
    from nltk.stem.porter import PorterStemmer
    return PorterStemmer()


def lead(sents, k=3):
    return list(range(min(k, len(sents))))


def random_pick(sents, key, seed, k=3):
    """The draw depends only on the seed and the ID of the article."""
    rng = np.random.default_rng([seed, zlib.crc32(str(key).encode())])
    return sorted(int(i) for i in rng.choice(len(sents), min(k, len(sents)), replace=False))


def textrank_scores(sents, damping=0.85, rounds=100):
    """TextRank (Mihalcea and Tarau, 2004): shared words / (log length + log length), then PageRank on this graph.

    Words are stemmed and very common words are left out, as the paper allows with its "syntactic filters"."""
    from src.text import words
    if not sents:
        return np.zeros(0)
    bags = [{stem(w) for w in words(s) if w not in STOP} for s in sents]
    n = len(sents)
    vocabulary = {w: i for i, w in enumerate(sorted(set().union(*bags)))}
    m = np.zeros((n, max(1, len(vocabulary))), dtype=np.float32)
    for i, bag in enumerate(bags):
        m[i, [vocabulary[w] for w in bag]] = 1
    shared = m @ m.T
    logs = np.log(np.maximum(m.sum(1), 1))
    bottom = logs[:, None] + logs[None, :]
    weight = np.divide(shared, bottom, out=np.zeros_like(shared), where=bottom > 0)
    np.fill_diagonal(weight, 0)
    total = weight.sum(1, keepdims=True)
    move = np.divide(weight, total, out=np.zeros_like(weight), where=total > 0)
    score = np.ones(n)
    for _ in range(rounds):
        new = (1 - damping) + damping * (score @ move)
        done = np.abs(new - score).max() < 1e-6
        score = new
        if done:
            break
    return score


def top(scores, k):
    """The k best positions, in the order of the text. The earlier sentence wins a tie."""
    return sorted(int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:k])


def textrank(sents, k=3, damping=0.85):
    return top(textrank_scores(sents, damping), k)


def fit_whole_text(sents, lengths, limit, damping=0.85):
    """Keep the most central sentences of the whole text, in order, while their token lengths fit in the limit."""
    keep, used = [], 0
    for i in np.argsort(-textrank_scores(sents, damping), kind="stable"):
        if used + lengths[i] <= limit:
            keep.append(int(i))
            used += lengths[i]
    return sorted(keep)


def _overlap(a, b):
    return sum((a & b).values())


def _f1(match, x, y):
    return 2 * match / (x + y) if match else 0.0


def oracle(sents, reference, k=3):
    """Greedy choice of up to k sentences, with the reference in hand. It is a ceiling, not a system."""
    from rouge_score.tokenize import tokenize
    parts = [tokenize(s, stemmer()) for s in sents]
    ref = tokenize(reference, stemmer())
    grams = lambda t: (Counter(t), Counter(zip(t, t[1:])))
    ref1, ref2 = grams(ref)
    sent_grams = [grams(p) for p in parts]
    picked, best, sum1, sum2 = [], 0.0, Counter(), Counter()
    while len(picked) < k:
        gains = []
        for i, (g1, g2) in enumerate(sent_grams):
            if i not in picked:
                a, b = sum1 + g1, sum2 + g2
                gains.append((_f1(_overlap(a, ref1), sum(a.values()), len(ref))
                              + _f1(_overlap(b, ref2), sum(b.values()), max(1, len(ref) - 1)), -i))
        if not gains or max(gains)[0] <= best:
            break
        best, i = max(gains)
        picked.append(-i)
        sum1, sum2 = sum1 + sent_grams[-i][0], sum2 + sent_grams[-i][1]
    return sorted(picked)
