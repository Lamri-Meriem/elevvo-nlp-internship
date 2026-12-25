"""Kaggle job 2: summaries of the news sample, the runs on shorter inputs, and MiniCheck. No ROUGE here.

    python -m src.run_summarize pilot|test
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

from src.data import ROOT, clean_article, clean_reference, load_config, load_split, read_json, write_json
from src.extractive import fit_whole_text
from src.text import sentences

OUT = Path(os.environ.get("OUTPUT_DIR", ROOT / "output"))


def generate(model, tokenizer, texts, limit, decoding, info):
    """Beam search in 16-bit numbers. Each text is cut at `limit` tokens. Sorted by length, original order restored."""
    settings = {k: v for k, v in decoding.items() if k != "batch_size"}
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    result, start, full = [None] * len(texts), time.time(), 0
    for k in range(0, len(order), decoding["batch_size"]):
        ids = order[k:k + decoding["batch_size"]]
        batch = tokenizer([texts[i] for i in ids], return_tensors="pt", padding=True, truncation=True, max_length=limit).to("cuda")
        with torch.inference_mode():
            out = model.generate(input_ids=batch.input_ids, attention_mask=batch.attention_mask, do_sample=False,
                                 decoder_start_token_id=2, forced_bos_token_id=0, forced_eos_token_id=2, **settings)
        full += int((out != tokenizer.pad_token_id).sum(1).ge(settings["max_length"]).sum())
        for i, t in zip(ids, tokenizer.batch_decode(out, skip_special_tokens=True)):
            result[i] = t.strip()
    info.update({"texts": len(texts), "seconds": round(time.time() - start, 1), "stopped_by_max_length": full})
    return result


def load_model(name, revision):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, revision=revision, dtype=torch.float16).cuda().eval()
    return model, tokenizer


def whole_article(tokenizer, text, limit, damping):
    """The sentences of the whole article that TextRank finds central, in order, as many as fit in the limit."""
    sents = sentences(text)
    lengths = [len(x) for x in tokenizer([" " + s for s in sents], add_special_tokens=False).input_ids]
    return " ".join(sents[i] for i in fit_whole_text(sents, lengths, limit - 2, damping))


def chunks(tokenizer, text, size):
    """Sentences grouped in pieces of at most `size` tokens, as in the code of the MiniCheck authors."""
    parts, now, used = [], [], 0
    for s in sentences(text):
        n = len(tokenizer(s, add_special_tokens=False).input_ids)
        if now and used + n > size:
            parts.append(" ".join(now))
            now, used = [], 0
        now.append(s)
        used += n
    return parts + ([" ".join(now)] if now else [])


def minicheck(cfg, articles, claims):
    """claims: {name: [sentences of article 0, ...]}. Support of a sentence: its best probability over the pieces of the article."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    f = cfg["fact_check"]
    tokenizer = AutoTokenizer.from_pretrained(f["model"], revision=f["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(f["model"], revision=f["revision"], dtype=torch.float16).cuda().eval()
    pieces = [chunks(tokenizer, a, f["chunk_tokens"]) for a in articles]
    pairs = [(name, i, j, p + tokenizer.eos_token + c) for name, sents in claims.items() for i, cs in enumerate(sents)
             for j, c in enumerate(cs) for p in pieces[i]]
    pairs.sort(key=lambda p: -len(p[3]))
    support = {name: [[0.0] * len(cs) for cs in sents] for name, sents in claims.items()}
    for k in range(0, len(pairs), 64):
        part = pairs[k:k + 64]
        batch = tokenizer([p[3] for p in part], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        with torch.inference_mode():
            probability = torch.softmax(model(**batch).logits.float(), 1)[:, 1].tolist()
        for (name, i, j, _), p in zip(part, probability):
            support[name][i][j] = max(support[name][i][j], round(p, 4))
    return support


def main(which):
    import transformers
    cfg, ids = load_config(), read_json(ROOT / "reports" / "results" / "sample_ids.json")
    split, rows = ("test", ids["test_rows"]) if which == "test" else ("validation", ids["pilot_rows"])
    data = load_split(cfg, split)
    assert [data.id[i] for i in rows] == ids[f"{which}_ids"]
    articles, references = [clean_article(data.article[i]) for i in rows], [clean_reference(data.highlights[i]) for i in rows]
    out = {"which": which, "ids": ids[f"{which}_ids"], "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "transformers": transformers.__version__, "runs": {}}
    save = lambda: write_json(OUT / "output.json", out)
    torch.manual_seed(cfg["seed"])
    model, tokenizer = load_model(cfg["model"]["name"], cfg["model"]["revision"])
    limit, decoding = cfg["model"]["max_input_tokens"], cfg["decoding"]
    coded = tokenizer(articles, return_offsets_mapping=True)
    out["tokens"] = [len(x) for x in coded.input_ids]
    # Position of the last character that the model sees (the last token kept is the end token).
    out["seen_characters"] = [len(a) if len(o) <= limit else o[limit - 2][1] for a, o in zip(articles, coded.offset_mapping)]

    def run(name, texts, cut):
        info = out["runs"][name] = {}
        out[name] = generate(model, tokenizer, texts, cut, decoding, info)
        save()
        print(name, info, flush=True)

    run("main", articles, limit)
    long = [i for i, t in enumerate(out["tokens"]) if t > limit]
    out["truncated_positions"] = long
    for size in cfg["truncation"]["shorter_inputs"]:
        run(f"first_{size}", [articles[i] for i in long], size)
    whole = [whole_article(tokenizer, articles[i], cfg["truncation"]["whole_article"], cfg["extractive"]["damping"]) for i in long]
    run("whole_article", whole, limit)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    start = time.time()
    own = [sentences(s) for s in out["main"]]
    claims = {"main": own, "reference": [r.split("\n") for r in references], "wrong_article": own[1:] + own[:1]}
    out["claims"], out["support"] = {k: claims[k] for k in ("main", "reference")}, minicheck(cfg, articles, claims)
    out["runs"]["minicheck"] = {"seconds": round(time.time() - start, 1)}
    save()
    print(json.dumps(out["runs"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
