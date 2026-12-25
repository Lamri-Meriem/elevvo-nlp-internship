"""Automatic checks of one summary against the FULL cleaned article. Each error counted later is defined here.

number_not_in_article   a number of the summary that the article never writes, in digits or as a word (one to twenty, tens)
name_not_in_article     a capitalised word inside a sentence of the summary that the article never uses, whatever its case
name_new_combination    two capitalised words side by side whose words are both in the article, but never side by side
notice                  a site notice instead of news: "Click here", "For confidential support", "will feature ... photos"

These checks read letters, not meaning. A flag is not always an error, and an error is not always flagged.
The first 3 sentences of the article must give zero flags in the first three checks: they are the control.
"""
import re

from src.text import sentences, words

UNITS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                 "seventeen eighteen nineteen twenty".split(), range(21)))
UNITS |= dict(zip("thirty forty fifty sixty seventy eighty ninety".split(), range(30, 100, 10)))
ORDINALS = dict(zip("first second third fourth fifth sixth seventh eighth ninth tenth".split(), range(1, 11)))
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
NOTICE = re.compile(r"click here|for confidential support|call the samaritans|will feature .{0,40}photos|ireport|"
                    r"back to mail ?online|for (?:the )?latest .{0,30}news", re.I)
CAP = re.compile(r"[A-Z][\w’'-]*")
FUNCTION = {"I", "I'm", "I've", "I'll", "I'd"}


def as_number(text):
    value = float(text.replace(",", "").rstrip("."))
    return int(value) if value == int(value) else value


def digit_numbers(text):
    return [as_number(x) for x in NUMBER.findall(text)]


def number_set(text):
    """Every number of the text, written in digits or as a word."""
    found = set(digit_numbers(text))
    parts = re.findall(r"[a-z]+", text.lower())
    for a, b in zip(parts, parts[1:] + [""]):
        if a in UNITS:
            found.add(UNITS[a])
            if UNITS[a] >= 20 and UNITS.get(b, 99) < 10:
                found.add(UNITS[a] + UNITS[b])
        if a in ORDINALS:
            found.add(ORDINALS[a])
    return found


def number_not_in_article(summary, article):
    known = number_set(article)
    return sorted({x for x in digit_numbers(summary) if x not in known})


def plain(word):
    return re.sub(r"['’]s?$", "", word.lower().replace("’", "'"))


def name_parts(word):
    return [p for p in re.split(r"[-']", plain(word)) if p]


def vocabulary(text):
    return {p for w in re.findall(r"[\w’'-]+", text) for p in name_parts(w)}


def capitalised(sentence):
    """Capitalised words that are not the first word of the sentence, in runs of words side by side."""
    tokens = re.findall(r"[\w’'-]+|[^\w\s]", sentence)
    runs, run, first = [], [], True
    for t in tokens:
        word = re.match(r"\w", t)
        if word and CAP.fullmatch(t) and t.replace("’", "'") not in FUNCTION and not first:
            run.append(t)
            if re.search(r"['’]s?$", t):    # "Britain's James" is not one name
                runs.append(run)
                run = []
        elif run:
            runs.append(run)
            run = []
        if word:
            first = False
        elif t in ":\"“‘'":
            first = True                # the word after a colon or an opening quote may be capitalised for another reason
    return runs + ([run] if run else [])


def name_not_in_article(summary, article):
    known = vocabulary(article)
    return sorted({w for s in sentences(summary) for run in capitalised(s) for w in run
                   if any(p not in known for p in name_parts(w))})


def name_new_combination(summary, article):
    known = vocabulary(article)
    flat = [plain(w) for w in re.findall(r"[\w’'-]+", article)]
    pairs = set(zip(flat, flat[1:]))
    return sorted({f"{a} {b}" for s in sentences(summary) for run in capitalised(s) for a, b in zip(run, run[1:])
                   if (plain(a), plain(b)) not in pairs and all(p in known for w in (a, b) for p in name_parts(w))})


def notice(summary, article=None):
    return [m.group(0) for m in NOTICE.finditer(summary)]


CHECKS = {"number_not_in_article": number_not_in_article, "name_not_in_article": name_not_in_article,
          "name_new_combination": name_new_combination, "notice": notice}


def check(summary, article):
    return {k: found for k, f in CHECKS.items() if (found := f(summary, article))}


def grams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def copying(summary, article):
    """How much of the summary is taken word for word from the article. Case and punctuation do not count.

    copied_sentences   sentences whose words are all side by side, in the same order, in the article
    copied_words       share of the words that are inside a group of 4 words also found in the article
    novel_2grams       share of the pairs of words that the article does not have
    longest_copy       the longest run of words also found in the article
    """
    a = words(article)
    text = " " + " ".join(a) + " "
    sents = [w for w in (words(s) for s in sentences(summary)) if w]
    full = [" " + " ".join(w) + " " in text for w in sents]
    s = [w for x in sents for w in x]
    four, two = set(grams(a, 4)), set(grams(a, 2))
    inside = [False] * len(s)
    for i, g in enumerate(grams(s, 4)):
        if g in four:
            inside[i:i + 4] = [True] * 4
    longest = 0
    for i in range(len(s)):
        while i + longest < len(s) and " " + " ".join(s[i:i + longest + 1]) + " " in text:
            longest += 1
    pairs = grams(s, 2)
    return {"sentences": len(sents), "copied_sentences": sum(full), "words": len(s), "copied_words": sum(inside),
            "pairs": len(pairs), "novel_2grams": sum(p not in two for p in pairs), "longest_copy": longest}
