"""Near-duplicates between two sets of texts: how much of a text is found, word for word, in ONE other text."""
from collections import Counter, defaultdict

from src.text import words


def groups(text, n):
    w = words(text)
    return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


def index(texts, n, common):
    """Which text owns each group of n words. Groups found in more than `common` texts are site notices, and are ignored."""
    owner, size = defaultdict(list), [0] * len(texts)
    for i, t in enumerate(texts):
        for g in groups(t, n):
            owner[g].append(i)
    owner = {g: o for g, o in owner.items() if len(o) <= common}
    for o in owner.values():
        for i in o:
            size[i] += 1
    return owner, size


def best_in(corpus, start, owner, size, n):
    """For each indexed text: the largest share of its groups found in one text of the corpus, and the row of that text.
    Also, for each corpus row, the largest share that it holds of any indexed text."""
    best, holds = {}, []
    for row, text in enumerate(corpus, start):
        hits = Counter(i for g in groups(text, n) for i in owner.get(g, ()))
        top = 0.0
        for i, count in hits.items():
            share = count / size[i]
            top = max(top, share)
            if share > best.get(i, (0, -1))[0]:
                best[i] = (share, row)
        holds.append(top)
    return best, holds


def _work(args):
    start, stop = args
    return best_in(_CORPUS[start:stop], start, _OWNER, _SIZE, _N)


def compare(texts, corpus, n, common, processes=1):
    """best share and row for each text, and what each corpus row holds. Several processes need a system with fork."""
    global _CORPUS, _OWNER, _SIZE, _N
    _CORPUS, _N = corpus, n
    _OWNER, _SIZE = index(texts, n, common)
    step = max(1, min(2000, len(corpus)))
    jobs = [(i, min(i + step, len(corpus))) for i in range(0, len(corpus), step)]
    if processes == 1:
        parts = [_work(j) for j in jobs]
    else:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(processes) as pool:
            parts = pool.map(_work, jobs, chunksize=1)
    best = [(0.0, -1)] * len(texts)
    for found, _ in parts:
        for i, value in found.items():
            best[i] = max(best[i], value)
    return best, [h for _, holds in parts for h in holds]
