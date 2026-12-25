"""Kaggle job 3 (bonus 2): one small summarizer on US bills, before and after fine-tuning. No ROUGE here.

    python -m src.run_finetune mini|full
"""
import os
import random
import sys
import time
from pathlib import Path

import torch

from src.data import ROOT, load_config, read_json, write_json
from src.run_data import clean_bill, load_bills
from src.run_summarize import generate

OUT = Path(os.environ.get("OUTPUT_DIR", ROOT / "output"))


def batches(tokenizer, texts, targets, order, size, b):
    for k in range(0, len(order), size):
        ids = order[k:k + size]
        x = tokenizer([texts[i] for i in ids], return_tensors="pt", padding=True, truncation=True, max_length=b["max_input_tokens"])
        y = tokenizer([targets[i] for i in ids], return_tensors="pt", padding=True, truncation=True,
                      max_length=b["max_target_tokens"]).input_ids
        x["labels"] = y.masked_fill(y == tokenizer.pad_token_id, -100)
        yield {k2: v.to("cuda") for k2, v in x.items()}


def validation_loss(model, tokenizer, texts, targets, b):
    model.eval()
    total = count = 0
    for batch in batches(tokenizer, texts, targets, list(range(len(texts))), 16, b):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            n = int((batch["labels"] != -100).sum())
            total += float(model(**batch).loss) * n
            count += n
    return round(total / count, 4)


def main(mode):
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
    cfg, ids = load_config(), read_json(ROOT / "reports" / "results" / "billsum_ids.json")
    b, bills = cfg["billsum"], load_bills(cfg)
    apart = set(ids["validation_rows"]) | set(ids["training_rows_removed"])
    source, target = [clean_bill(t) for t in bills["train"].text], [clean_bill(t) for t in bills["train"].summary]
    train = [i for i in range(len(source)) if i not in apart and source[i] and target[i]]
    assert len(train) == ids["training_rows_used"]
    valid = ids["validation_rows"]
    if mode == "mini":                      # the test split is not opened in a mini run
        train, valid = train[:200], valid[:20]
        test, test_ids = [source[i] for i in valid], valid
    else:
        test_ids = ids["test_rows"]
        test = [clean_bill(bills["test"].text[i]) for i in test_ids]
    valid_x, valid_y = [source[i] for i in valid], [target[i] for i in valid]
    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(b["model"], revision=b["model_revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(b["model"], revision=b["model_revision"], dtype=torch.float32).cuda()
    out = {"mode": mode, "test_rows": test_ids, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "transformers": transformers.__version__, "parameters": sum(p.numel() for p in model.parameters()),
           "training_bills": len(train), "runs": {}, "validation_loss": {}, "training_loss": []}
    save = lambda: write_json(OUT / "output.json", out)

    def summarize(name, **change):
        info = out["runs"][name] = {}
        model.eval()
        with torch.autocast("cuda", dtype=torch.float16):
            out[name] = generate(model, tokenizer, test, b["max_input_tokens"], {**b["decoding"], **change}, info)
        save()
        print(name, info, flush=True)

    out["validation_loss"]["before"] = validation_loss(model, tokenizer, valid_x, valid_y, b)
    summarize("before")
    summarize("before_long", min_length=b["long_min_length"])

    steps = b["epochs"] * -(-len(train) // b["batch_size"])
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    rest = [p for n, p in model.named_parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": b["weight_decay"]}, {"params": rest, "weight_decay": 0.0}],
                                  lr=b["learning_rate"])
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * b["warmup_share"]), steps)
    scaler, shuffle = torch.amp.GradScaler("cuda"), random.Random(cfg["seed"])
    start, step, running = time.time(), 0, []
    for epoch in range(1, b["epochs"] + 1):
        order = train[:]
        shuffle.shuffle(order)
        model.train()
        for batch in batches(tokenizer, source, target, order, b["batch_size"], b):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            step += 1
            running.append(float(loss.detach()))
            if step % 100 == 0 or step == steps:
                out["training_loss"].append([step, round(sum(running) / len(running), 4)])
                print(f"step {step}/{steps} loss {out['training_loss'][-1][1]} {time.time() - start:.0f}s", flush=True)
                running = []
        out["validation_loss"][f"epoch_{epoch}"] = validation_loss(model, tokenizer, valid_x, valid_y, b)
        save()
        print("validation loss", out["validation_loss"], flush=True)
    out["training"] = {"steps": steps, "seconds": round(time.time() - start, 1)}
    summarize("after")                      # always the last epoch: nothing is chosen with the validation loss
    if mode == "full":
        model.half().save_pretrained(OUT / "model")
        tokenizer.save_pretrained(OUT / "model")
    save()


if __name__ == "__main__":
    main(sys.argv[1])
