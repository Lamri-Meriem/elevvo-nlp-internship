"""Data facts for the README: sizes, and which simple clues separate matches from other pairs.

    python -m src.shortcuts     # training and validation, saved in reports/results/data.json
"""
import numpy as np

from src.data import ROOT, SPLITS, load_relations, load_split, write_json
from src.metrics import Pairs, words

if __name__ == "__main__":
    out, splits = {}, {s: load_split(s) for s in SPLITS}
    for s, m in splits.items():
        out[s] = {"topics": int(m.topic.nunique()), "mentions": len(m),
                  "papers": int(m.paper.nunique()), "words_per_mention_median": float(m.text.str.split().str.len().median())}
    for s in ("train", "validation"):
        m, p = splits[s], Pairs(splits[s])
        size = m.groupby(["topic", "cluster"]).size()
        out[s] |= {"clusters": len(size), "clusters_with_one_mention": int((size == 1).sum()),
                   "links": sum(len(v) for v in load_relations(s).values()),
                   "pairs": len(p.i), "match_share": float(p.gold.mean()),
                   "hard_10_topics": int(m[m.hard_10].topic.nunique()), "hard_20_topics": int(m[m.hard_20].topic.nunique())}
        norm, paper = m.norm.to_numpy(), m.paper.to_numpy()
        count = np.array([len(n.split()) for n in norm])
        last = np.array([n.split()[-1] for n in norm])
        clues = {"same text": ~p.views["different_wording"], "at least one shared word": ~p.views["no_shared_word"],
                 "same last word": last[p.i] == last[p.j], "same number of words": count[p.i] == count[p.j],
                 "same paper": paper[p.i] == paper[p.j]}
        out[s]["clues"] = {k: {"in_matches": float(v[p.gold].mean()), "in_other_pairs": float(v[~p.gold].mean()),
                               "f1_alone": float(2 * (v & p.gold).sum() / (v.sum() + p.gold.sum()))} for k, v in clues.items()}
    seen_paper, seen_text = set(splits["train"].paper), set(splits["train"].norm)
    for s in ("validation", "test"):
        out[s] |= {"mentions_from_a_training_paper": float(splits[s].paper.isin(seen_paper).mean()),
                   "mentions_with_a_training_text": float(splits[s].norm.isin(seen_text).mean())}
    write_json(ROOT / "reports" / "results" / "data.json", out)
    for s, v in out.items():
        print(s, v)
