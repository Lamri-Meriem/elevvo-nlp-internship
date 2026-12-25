"""Build the private Kaggle notebooks.

    python -m src.kaggle_jobs build check      # pilot translations, alignment, overlap with OPUS
    python -m src.kaggle_jobs build translate  # the evaluation sample, main model first
    python -m src.kaggle_jobs build normalized # the same, with normalized punctuation in the source

The notebooks download the public dataset themselves. Only row numbers are sent to Kaggle.
Push with:  kaggle kernels push -p kaggle_work/<job> --accelerator NvidiaTeslaT4
"""
import json
import sys

from src.data import RESULTS, ROOT, load_config, read_json, write_json

WORK = ROOT / "kaggle_work"

COMMON = r'''
import collections, gc, io, json, re, subprocess, time, unicodedata, urllib.request, zipfile
import numpy as np, pandas as pd, torch, transformers
from transformers import AutoModel, AutoTokenizer, MarianMTModel, MarianTokenizer
CFG = json.loads(CFG_TEXT); IDS = json.loads(IDS_TEXT)
OUT = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__, "seconds": {}}
def save():
    json.dump(OUT, open("output.json", "w", encoding="utf-8"), ensure_ascii=False)
d = CFG["data"]
urllib.request.urlretrieve(f"https://huggingface.co/datasets/{d['dataset']}/resolve/{d['revision']}/{d['file']}", "/tmp/pgv.parquet")
import hashlib
assert hashlib.sha256(open("/tmp/pgv.parquet", "rb").read()).hexdigest() == d["sha256"]
corpus = pd.read_parquet("/tmp/pgv.parquet")
torch.manual_seed(CFG["seed"])

def translate(which, texts):
    """Beam search in float32, sorted by length, original order restored."""
    m, c = CFG["models"][which], CFG["decoding"]
    tok = MarianTokenizer.from_pretrained(m["name"], revision=m["revision"])
    model = MarianMTModel.from_pretrained(m["name"], revision=m["revision"]).float().cuda().eval()
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    result, start, cut = [None] * len(texts), time.time(), 0
    for k in range(0, len(order), c["batch_size"]):
        ids = order[k:k + c["batch_size"]]
        batch = tok([texts[i] for i in ids], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            out = model.generate(**batch, num_beams=c["num_beams"], max_new_tokens=c["max_new_tokens"], do_sample=False)
        cut += int((out[:, 1:] != model.config.pad_token_id).sum(1).ge(c["max_new_tokens"]).sum())
        for i, t in zip(ids, tok.batch_decode(out, skip_special_tokens=True)):
            result[i] = t
    OUT["seconds"][which] = round(time.time() - start, 1)
    OUT.setdefault("reached_max_length", {})[which] = cut
    OUT.setdefault("unknown_tokens_in_source", {})[which] = int(sum(tok.unk_token_id in tok(t).input_ids for t in texts))
    del model; gc.collect(); torch.cuda.empty_cache()
    return result

def labse(texts):
    global LABSE
    try:
        LABSE
    except NameError:
        name, revision = CFG["alignment"]["model"], CFG["alignment"]["revision"]
        LABSE = (AutoTokenizer.from_pretrained(name, revision=revision),
                 AutoModel.from_pretrained(name, revision=revision).cuda().eval())
    tok, model = LABSE
    vectors = []
    for k in range(0, len(texts), 64):
        b = tok(texts[k:k + 64], return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        with torch.inference_mode():
            v = model(**b).pooler_output
        vectors.append(torch.nn.functional.normalize(v, dim=1).cpu())
    return torch.cat(vectors)

def similarity(a, b):
    return [round(float(x), 4) for x in (labse(a) * labse(b)).sum(1)]
'''

CHECK = r'''
pilot, ev = IDS["pilot"], IDS["evaluation"]
en = lambda ids: [corpus.en[i] for i in ids]
fr = lambda ids: [corpus.fr[i] for i in ids]
near = [i + 1 if i + 1 < len(corpus) else i - 1 for i in pilot]
OUT["pilot_ids"], OUT["evaluation_ids"] = pilot, ev
OUT["labse_pilot"] = similarity(en(pilot), fr(pilot))
OUT["labse_pilot_next_row"] = similarity(en(pilot), fr(near))
OUT["labse_evaluation"] = similarity(en(ev), fr(ev))
save()
for which in ("main", "second"):
    OUT["pilot_" + which] = translate(which, en(pilot)); save()

def key(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    return re.sub(r"[\W_]+", " ", "".join(c for c in t if not unicodedata.combining(c))).strip()
all_en, all_fr = [key(t) for t in corpus.en], [key(t) for t in corpus.fr]
OUT["opus"] = {}
for version in ("v2015", "v2017q3", "v2018q4"):
    for host in ("https://object.pouta.csc.fi/OPUS-GlobalVoices", "https://opus.nlpl.eu/download.php?f=GlobalVoices"):
        try:
            with urllib.request.urlopen(f"{host}/{version}/moses/en-fr.txt.zip", timeout=60) as r:
                raw, date = r.read(), r.headers.get("Last-Modified")
            z = zipfile.ZipFile(io.BytesIO(raw))
            name = {s: next(n for n in z.namelist() if n.endswith(".en-fr." + s)) for s in ("en", "fr")}
            o = {s: [key(t) for t in z.read(name[s]).decode("utf-8").split("\n")] for s in name}
            english, pairs = set(o["en"]), set(zip(o["en"], o["fr"]))
            in_en = np.array([e in english for e in all_en]); in_pair = np.array([p in pairs for p in zip(all_en, all_fr)])
            OUT["opus"][version] = {"source": host, "last_modified": date, "lines": len(o["en"]),
                "english_found_all": int(in_en.sum()), "pair_found_all": int(in_pair.sum()),
                "english_found_evaluation": [int(i) for i in ev if in_en[i]], "pair_found_evaluation": [int(i) for i in ev if in_pair[i]]}
            break
        except Exception as error:
            OUT["opus"][version] = {"source": host, "error": repr(error)[:300]}
    save()
print({k: (v if not isinstance(v, list) else len(v)) for k, v in OUT.items() if k != "opus"})
'''

TRANSLATE = r'''
ev = IDS["evaluation"]
source = [corpus.en[i] for i in ev]
OUT["evaluation_ids"] = ev
for which in ("main", "second"):
    OUT[which] = translate(which, source); save()
for which in ("main", "second"):
    OUT["labse_" + which] = similarity(source, OUT[which]); save()
print(OUT["gpu"], OUT["seconds"], OUT["reached_max_length"])
'''

NORMALIZED = r'''
subprocess.run(["pip", "install", "-q", "sacremoses==0.1.1"], check=True)
from sacremoses import MosesPunctNormalizer
clean = MosesPunctNormalizer("en").normalize
ev = IDS["evaluation"]
source = [clean(corpus.en[i]) for i in ev]
OUT["evaluation_ids"], OUT["source"] = ev, source
for which in ("main", "second"):
    OUT[which] = translate(which, source); save()
print(OUT["gpu"], OUT["seconds"], OUT["reached_max_length"], OUT["unknown_tokens_in_source"])
'''


def build(job):
    cfg, ids = load_config(), read_json(RESULTS / "sample_ids.json")
    ids = {k: ids[k] for k in ("pilot", "evaluation")}
    cells = [f"CFG_TEXT = {json.dumps(cfg)!r}\nIDS_TEXT = {json.dumps(ids)!r}", COMMON, {"check": CHECK, "translate": TRANSLATE, "normalized": NORMALIZED}[job]]
    book = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c.strip()}
                      for c in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    folder = WORK / job
    write_json(folder / "notebook.ipynb", book)
    user = json.loads((WORK / "user.json").read_text())["user"]
    write_json(folder / "kernel-metadata.json", {
        "id": f"{user}/mt-evaluation-{job}", "title": f"mt evaluation {job}", "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []})
    print("Built", folder)


if __name__ == "__main__":
    build(sys.argv[2])
