"""Which characters can each model write? A character that is in no token of the vocabulary cannot be written.

    python -m src.vocabulary
"""
import json
import urllib.request

from src.data import RESULTS, load_config, read_json, write_json

CHARACTERS = {"signs": "@#%&_[]", "quotes and dots": "'’‘\"“”«»…", "French letters": "àâäçéèêëîïôöùûüÿœæÀÂÇÉÈÊÎÔŒ",
              "letters of other languages": "áãåíñóõúıışğćčđłńřśšýžşțßø"}


def download(url, tries=4):
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError:          # a slow connection: try again
            if not left:
                raise


def main():
    out = {}
    for which, m in load_config()["models"].items():
        url = f"https://huggingface.co/{m['name']}/resolve/{m['revision']}/vocab.json"
        known = set("".join(t for t in json.loads(download(url)) if not t.startswith("<")))
        out[which] = {"model": m["name"], "missing": {k: "".join(c for c in dict.fromkeys(v) if c not in known) for k, v in CHARACTERS.items()}}
        print(which, out[which]["missing"])
    path = RESULTS / "translations.json"
    if path.exists():
        rows = [r for r in read_json(path)["rows"] if r["aligned"]]
        for which in out:
            gone = set("".join(out[which]["missing"].values())) - set("'’‘\"“”«»…")
            out[which]["scored_sentences_with_a_missing_character"] = {
                side: sum(bool(gone & set(r[side])) for r in rows) for side in ("en", "fr")}
    write_json(RESULTS / "vocabulary.json", out)


if __name__ == "__main__":
    main()
