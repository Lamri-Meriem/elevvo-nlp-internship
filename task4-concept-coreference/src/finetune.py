"""Idea 2: train the general model on the SciCo training topics.

Each step reads one topic. Two mentions of one concept should have a cosine similarity above 0.5,
all other pairs of the topic (parent and child too) below it.

    python -m src.finetune time     # time a few steps
    python -m src.finetune          # train, one saved model per epoch, continues after a restart
"""
import os
import random
import sys
import time

import numpy as np

from src.data import ROOT, load_config, load_split, read_json, write_json
from src.embed import load_model

FOLDER = ROOT / "models" / "finetuned"


def pair_loss(vectors, clusters, scale=20.0, middle=0.5):
    """Yes/no loss over all pairs of one topic."""
    import torch
    v = torch.nn.functional.normalize(vectors, dim=1)
    i, j = torch.triu_indices(len(v), len(v), 1)
    same = (clusters[i] == clusters[j]).float()
    return torch.nn.functional.binary_cross_entropy_with_logits(scale * ((v @ v.T)[i, j] - middle), same)


def topics_of(train, texts):
    return [(np.asarray(texts, dtype=object)[r], train.cluster.to_numpy()[r])
            for r in train.groupby("topic", sort=False).indices.values()]


def step(net, texts, clusters, rng, max_mentions):
    import torch
    pick = sorted(rng.sample(range(len(texts)), min(max_mentions, len(texts))))
    inputs = net.preprocess(list(texts[pick]))
    return pair_loss(net(inputs)["sentence_embedding"], torch.tensor(clusters[pick]))


def train(texts, rows, stop_after=None):
    import torch
    cfg = load_config()["finetune"]
    seed = load_config()["seed"]
    log = read_json(FOLDER / "log.json") if (FOLDER / "log.json").exists() else {"epochs": []}
    done = len(log["epochs"])
    if done >= cfg["epochs"]:
        return log
    net = load_model("general")
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=0.01)
    data = topics_of(rows, texts)
    total = cfg["epochs"] * len(data)
    warm = total // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / (total - warm)))
    if done:
        state = torch.load(FOLDER / "state.pt", weights_only=True)
        net.load_state_dict(state["net"]), optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
    for epoch in range(done, cfg["epochs"]):
        torch.manual_seed(seed + epoch)
        rng, start, losses = random.Random(seed + epoch), time.time(), []
        order = list(range(len(data)))
        rng.shuffle(order)
        net.train()
        for n, k in enumerate(order, 1):
            loss = step(net, *data[k], rng, cfg["max_mentions"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step(), schedule.step(), optimizer.zero_grad()
            losses.append(loss.item())
            if n % 20 == 0 or stop_after:
                print(f"epoch {epoch + 1} topic {n}/{len(data)} loss {np.mean(losses[-20:]):.3f} "
                      f"{(time.time() - start) / n:.1f}s per topic", flush=True)
            if n == stop_after:
                return None
        net.eval()
        FOLDER.mkdir(parents=True, exist_ok=True)
        net.save(str(FOLDER / f"epoch-{epoch + 1}"))
        torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict()}, FOLDER / "state.pt")
        log["epochs"].append({"loss": float(np.mean(losses)), "seconds": time.time() - start})
        write_json(FOLDER / "log.json", log)
    return log


def load_finetuned(epoch):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(os.cpu_count())
    return SentenceTransformer(str(FOLDER / f"epoch-{epoch}"), device="cpu")


if __name__ == "__main__":
    from src.ideas import mention_texts
    rows = load_split("train")
    print(train(mention_texts(rows), rows, stop_after=8 if sys.argv[1:] == ["time"] else None))
