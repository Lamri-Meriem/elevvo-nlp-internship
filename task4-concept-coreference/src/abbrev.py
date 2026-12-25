"""Idea 4: replace an abbreviation by its long form, when the topic's own text explains it.

"Natural Language Inference ( NLI )" explains NLI. The explanation can come from any paper of the topic.
"""
import collections

from src.data import normalize, read_raw


def find_pairs(tokens):
    """(abbreviation, long form) for every "long form ( ABBR )" whose first letters agree."""
    for k in range(1, len(tokens) - 2):
        short = tokens[k + 1].rstrip("s")
        if tokens[k] != "(" or tokens[k + 2] != ")" or not (2 <= len(short) <= 8 and sum(c.isupper() for c in short) >= 2):
            continue
        letters = [c for c in short.lower() if c.isalnum()]
        words = [w for w in tokens[max(0, k - 2 * len(letters) - 2):k] if w.isalnum() or "-" in w and len(w) > 1]
        parts = [(p, w) for w in words for p in w.replace("-", " ").split()]
        if len(parts) >= len(letters) and [p[0].lower() for p, _ in parts[-len(letters):]] == letters:
            yield short, " ".join(p for p, _ in parts[-len(letters):])


def dictionaries(split):
    """{topic: {abbreviation: its most frequent long form}}. Only the text is used, never the clusters."""
    out = {}
    for t in read_raw(split).itertuples():
        found = collections.defaultdict(collections.Counter)
        for paragraph in t.tokens:
            for short, long in find_pairs(list(paragraph)):
                found[short][long.lower()] += 1
        out[int(t.id)] = {s: c.most_common(1)[0][0] for s, c in found.items()}
    return out


def expand(text, known):
    """The mention with its abbreviations written out. "long form ( ABBR )" keeps only the long form."""
    out, changed, plain = [], False, normalize(text)
    for w in text.split():
        long = known.get(w) or (known.get(w[:-1]) if w.endswith("s") else None)
        changed |= long is not None
        if long is None:
            out.append(w)
        elif normalize(long) not in plain:
            out += long.split()
    return " ".join(" ".join(out).replace("( )", " ").split()) if changed else text
