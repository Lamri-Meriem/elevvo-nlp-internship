"""Build the private Kaggle notebooks. They hold the code of src/, and download the public data themselves.

    python -m src.kaggle_jobs data            # samples, duplicates, lengths (no GPU)
    python -m src.kaggle_jobs pilot           # 200 validation articles, to try the code
    python -m src.kaggle_jobs finetune-mini   # a few bills of the training split, to try the code
    python -m src.kaggle_jobs test            # the test sample
    python -m src.kaggle_jobs finetune        # bonus 2
    python -m src.kaggle_jobs bill-memory     # after the scores: test summaries that look like training summaries (no GPU)

It needs a file kaggle_work/user.json with your Kaggle name: {"user": "..."}. Push with:
    kaggle kernels push -p kaggle_work/<job> --accelerator NvidiaTeslaT4
"""
import base64
import json
import sys
import zlib

from src.data import RESULTS, ROOT, write_json

WORK = ROOT / "kaggle_work"
JOBS = {"data": ("src.run_data", ""), "pilot": ("src.run_summarize", "pilot"), "test": ("src.run_summarize", "test"),
        "finetune-mini": ("src.run_finetune", "mini"), "finetune": ("src.run_finetune", "full"),
        "bill-memory": ("src.bill_checks", "share")}
RUN = r'''
import base64, json, os, pathlib, subprocess, sys, zlib
root = pathlib.Path("/tmp/project")
for name, text in json.loads(zlib.decompress(base64.b64decode(FILES))).items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rouge-score==0.1.2", "nltk==3.10.4"], check=True)
env = dict(os.environ, OUTPUT_DIR="/kaggle/working", CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false")
subprocess.run([sys.executable, "-m", MODULE] + ARGS, cwd=root, env=env, check=True)
'''


def build(job):
    module, argument = JOBS[job]
    paths = [ROOT / "config.yaml", *sorted((ROOT / "src").glob("*.py"))]
    if job != "data":
        paths.append(RESULTS / ("billsum_ids.json" if job.startswith(("finetune", "bill")) else "sample_ids.json"))
    files = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in paths}
    packed = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode()
    first = f"FILES = {packed!r}\nMODULE = {module!r}\nARGS = {[argument] if argument else []!r}"
    book = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c.strip()}
                      for c in (first, RUN)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    folder = WORK / job
    write_json(folder / "notebook.ipynb", book)
    user = json.loads((WORK / "user.json").read_text())["user"]
    write_json(folder / "kernel-metadata.json", {
        "id": f"{user}/summarization-{job}", "title": f"summarization {job}", "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": job not in ("data", "bill-memory"),
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []})
    print("Built", folder)


if __name__ == "__main__":
    build(sys.argv[1])
