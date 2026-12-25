"""Idea 1: remove filler words and join broken hyphens before the embedding."""
import collections
import itertools
import re

from src.data import normalize


def filler_words(train, min_pairs=10, min_topics=3, min_same=0.8):
    """Words that rarely change the concept: when two training mentions differ only by this word,
    at least 80% of the pairs are the same concept."""
    seen = collections.defaultdict(lambda: [0, 0, set()])
    for topic, g in train.groupby("topic"):
        rows = [(frozenset(n.split()), c) for n, c in zip(g.norm, g.cluster)]
        for (a, c), (b, d) in itertools.combinations(rows, 2):
            if len(a ^ b) == 1 and (a < b or b < a):
                s = seen[next(iter(a ^ b))]
                s[0] += c == d
                s[1] += 1
                s[2].add(topic)
    return sorted(w for w, (same, n, topics) in seen.items()
                  if n >= min_pairs and len(topics) >= min_topics and same / n >= min_same)


def clean(text, fillers):
    """The mention without filler words. If nothing is left, the mention stays as it is."""
    joined = re.sub(r"\s*-\s*", "-", text)
    kept = [w for w in joined.split() if normalize(w) and normalize(w) not in fillers]
    return " ".join(kept) or joined
