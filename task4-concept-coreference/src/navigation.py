"""Bonus, part 2: a small search task. Do parent and child links find more relevant papers, at what cost?

Start from one mention. Open the papers that a strategy points to. Count how many are relevant.
Relevant papers mention the same gold concept or one below it ("wide": or one above it).
"""
import numpy as np

from src.hierarchy import above
from src.metrics import interval, resamples

STRATEGIES = ["same cluster", "+ children", "+ parents", "+ both", "similar, same cost as + children",
              "similar, same cost as + both"]


def search(mentions, labels, links, relations, x):
    """One row per starting mention and strategy: found, opened, relevant (strict and wide)."""
    labels, gold, paper = np.asarray(labels), mentions.cluster.to_numpy(), mentions.paper.to_numpy()
    out = []
    for t, (topic, rows) in enumerate(mentions.groupby("topic", sort=False).indices.items()):
        below, kids = above(relations[topic]), links[topic]
        gold_up, up = {}, {}
        for p, cs in below.items():
            for c in cs:
                gold_up.setdefault(c, set()).add(p)
        for p, cs in kids.items():
            for c in cs:
                up.setdefault(c, set()).add(p)
        in_gold = {c: set(paper[rows[gold[rows] == c]]) for c in set(gold[rows])}
        in_pred = {c: set(paper[rows[labels[rows] == c]]) for c in set(labels[rows])}
        reach = lambda table, cs: set().union(*[table[c] for c in cs]) if cs else set()
        near = x[rows] @ x[rows].T
        for k, i in enumerate(rows):
            me, g, c = {paper[i]}, gold[i], labels[i]
            strict = reach(in_gold, {g} | below.get(g, set())) - me
            wide = strict | (reach(in_gold, gold_up.get(g, set())) - me)
            same = in_pred[c] - me
            opened = {"same cluster": same, "+ children": same | (reach(in_pred, kids.get(c, set())) - me),
                      "+ parents": same | (reach(in_pred, up.get(c, set())) - me)}
            opened["+ both"] = opened["+ children"] | opened["+ parents"]
            ranked = [p for p in dict.fromkeys(paper[rows[np.argsort(-near[k], kind="stable")]]) if p not in me]
            for name in ("+ children", "+ both"):
                opened[f"similar, same cost as {name}"] = set(ranked[:len(opened[name])])
            for s, name in enumerate(STRATEGIES):
                got = opened[name]
                out.append((t, s, g in below, len(got), len(strict), len(got & strict), len(wide), len(got & wide)))
    return np.array(out)


def report(table, only_parents=False):
    """Totals over all starting mentions, with intervals that resample topics."""
    if only_parents:
        table = table[table[:, 2] == 1]
    topics = np.unique(table[:, 0])
    draws, sums, out = resamples(len(topics)), {}, {}
    for s, name in enumerate(STRATEGIES):
        part = table[table[:, 1] == s]
        sums[name] = np.array([np.append(part[part[:, 0] == t][:, 3:].sum(0), (part[:, 0] == t).sum()) for t in topics])
        opened, strict, got, wide, got_wide, n = sums[name].sum(0)
        b = (draws @ sums[name]).T
        out[name] = {"recall": got / strict, "recall_ci": interval(b[2] / b[1]), "papers_opened": opened / n,
                     "useful": got / opened, "useful_ci": interval(b[2] / b[0]),
                     "wide_recall": got_wide / wide, "wide_useful": got_wide / opened, "starts": int(n)}

    def gap(a, b, top, bottom):
        x, y = sums[a], sums[b]
        d = (draws @ x[:, top]) / (draws @ x[:, bottom]) - (draws @ y[:, top]) / (draws @ y[:, bottom])
        return {"gain": float(x[:, top].sum() / x[:, bottom].sum() - y[:, top].sum() / y[:, bottom].sum()),
                "ci": interval(d)}
    pairs = [("+ children", "same cluster"), ("+ children", "similar, same cost as + children"),
             ("+ parents", "same cluster"), ("+ both", "similar, same cost as + both")]
    out["differences"] = {f"{a} minus {b}": {"recall": gap(a, b, 2, 1), "wide_recall": gap(a, b, 4, 3)} for a, b in pairs}
    return {k: ({a: (float(b) if isinstance(b, np.floating) else b) for a, b in v.items()}) for k, v in out.items()}
