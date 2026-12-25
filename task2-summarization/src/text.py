"""Sentences and words."""
import re
from functools import lru_cache

from src.data import ROOT

NLTK_DATA = ROOT / ".nltk_data"


@lru_cache(maxsize=1)
def splitter():
    """The English sentence splitter of NLTK (Punkt), downloaded once into this folder."""
    import nltk
    nltk.data.path.insert(0, str(NLTK_DATA))
    try:
        nltk.data.find("tokenizers/punkt_tab/english")
    except LookupError:
        nltk.download("punkt_tab", download_dir=str(NLTK_DATA), quiet=True)
    return nltk.sent_tokenize


def sentences(text):
    """Pieces without any letter or digit, such as a lone full stop, are joined to the sentence before."""
    result = []
    for s in splitter()(text):
        s = s.strip()
        if result and not re.search(r"\w", s):
            result[-1] += " " + s
        elif s:
            result.append(s)
    return result


def words(text):
    """Lower-case words and numbers, without punctuation. "3,000" stays one word, and so does "don't"."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"'s\b|'(?=\s|$)", "", text)
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+(?:'[^\W\d_]+)?", text)
