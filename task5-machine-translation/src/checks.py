"""Automatic checks for error types that repeat. Written with the pilot rows only.

A flag is a suspicion, not a proof. So every check is also run on the human reference: the rate there
shows how often the check complains about a normal translation.
"""
import re
import unicodedata

from src.metrics import same_typography

NEG_EN = re.compile(r"(?<!whether or )\b(not|never|no|none|nobody|nothing|nowhere|neither|nor|cannot|without)\b|n't\b", re.I)
NEG_FR = re.compile(r"\b(ne|pas|jamais|rien|aucune?s?|nulle?s?|nullement|sans|ni|non|guère|sinon)\b|\bn'|"
                    r"\b(impossible|incapable|absence|manqu\w*|refus\w*|faute|échou\w*|peine|interdi\w*)\b", re.I)
STRONG_FR = re.compile(r"\b(pas|jamais|rien|aucune?s?)\b", re.I)
WEAK_EN = re.compile(r"\b(un|in|im|ir|il|dis|non-?)\w+|\w+less\b|\b(fail\w*|refus\w*|lack\w*|hardly|barely|rarely|few|little|only|until|"
                     r"before|unless|than|avoid\w*|prevent\w*|stop\w*|den(y|ied|ies)|any\w*|ever|yet|but|if|too|wrong|miss\w*|far|"
                     r"rather|instead|step\w*|pace|away|out|least|just|absent|illegal|ban\w*)\b", re.I)
WORDS_FR = dict(zip(range(0, 21), "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze "
                                  "seize dix-sept dix-huit dix-neuf vingt".split()))
ENGLISH = set("the of and is are was were that with this for from have has not they their which who will would to in on it".split())
SENTENCE_END = re.compile(r"[.!?]['\")\]]*\s+(?=[\"'(\[]*[A-ZÀ-Þ0-9@#])")

# term: (pattern in the English source, usual French forms). The usual forms were checked on the
# references of rows outside the sample (see reports/results/glossary.json).
GLOSSARY = {
    "blogger": (r"\bbloggers?\b", r"\bblogu?eu(r|se)s?\b|\bbloggers?\b"),
    "netizen": (r"\bnetizens?\b", r"internaute|net-?citoyen|cybercitoyen|citoyens? du net|netizen"),
    "social media": (r"\bsocial media\b", r"(médias?|réseaux?) sociaux|réseau social|média social"),
    "citizen media": (r"\bcitizen media\b", r"médias? citoyens?"),
    "blog post": (r"\b(blog ?posts?|this post|his post|her post|a post)\b", r"\b(billet|article|post|publication|message|note)s?\b"),
    "activist": (r"\bactivists?\b", r"militant|activiste"),
    "protester": (r"\b(protesters?|protestors?|demonstrators?)\b", r"manifestant|protestataire|contestataire"),
    "human rights": (r"\bhuman rights\b", r"droits? (de l'homme|humains?|de la personne|des hommes|de l'être humain)|droits-de-l'hommiste"),
    "freedom of expression": (r"\b(freedom of (speech|expression)|free (speech|expression))\b", r"liberté d(e parole|'expression|e s'exprimer)|libre expression|parole libre"),
    "mainland China": (r"\bmainland\b", r"continent|métropole"),
    "special coverage": (r"\bspecial coverage\b", r"dossier|couverture spéciale|reportage spécial|page spéciale"),
    "crackdown": (r"\bcrackdowns?\b", r"répressi|réprim|mesures|tour de vis"),
    "whistleblower": (r"\bwhistle-?blow\w*\b", r"lanceu(r|se)s? d'alerte|donneu(r|se)s? d'alerte|dénonciat"),
    "lawmaker": (r"\b(lawmakers?|legislators?)\b", r"législateur|député|parlementaire|élu"),
    "ruling party": (r"\bruling (\w+ )?party\b", r"parti (\w+ )?(au pouvoir|dirigeant)|parti gouvernemental"),
    "advocacy": (r"\b(advocacy|advocates?)\b", r"défen[sd]|plaid|militan|promo|advocacy|sensibilis|partisan|préconis|prôn|avocat"),
    "footage": (r"\bfootage\b", r"image|vidéo|séquence|film|enregistrement"),
    "hashtag": (r"\bhashtags?\b", r"hashtag|mot-?(dièse|clic|clé|balise)|mots-?(dièses?|clics?|clés?)|balise|dièse"),
    "indigenous": (r"\bindigenous\b", r"indigène|autochtone|indien|amérindien|aborigène|local|natif"),
    "government": (r"\bgovernments?\b", r"gouvernement|État|pouvoir|autorités|administration"),
}


def plain(text):
    return same_typography(text)


def numbers(text):
    """Digit strings, with thousands separators removed: 1,000 and 1 000 are the same."""
    text = re.sub(r"(?<=\d)[ ,.](?=\d{3}(\D|$))", "", plain(text))
    return re.findall(r"\d+", text)


def lost_numbers(source, output):
    have, low = "|".join(numbers(output)), plain(output).lower()
    lost = []
    for n in numbers(source):
        spelled = int(n) in WORDS_FR and re.search(rf"\b{WORDS_FR[int(n)]}\b", low)
        if n not in have and not spelled:
            lost.append(n)
    return lost


def tokens(text):
    return re.findall(r"[@#]?\w+(?:[-']\w+)*", plain(text))


def kept_names(source, reference):
    """Capitalised words of the source that the human translator left as they are."""
    there = set(tokens(reference))
    return sorted({t for t in tokens(source) if re.match(r"[A-ZÀ-Þ]", t) and len(t) > 2 and t in there})


def special(source):
    """@names, #tags, and capitalised words with a letter outside plain English."""
    return sorted(set(re.findall(r"(?<!\w)[@#]\w+", plain(source))) |
                  {t for t in tokens(source) if re.match(r"[A-ZÀ-Þ]", t) and not t.isascii()})


def handles(source):
    return sorted(set(re.findall(r"(?<!\w)[@#]\w+|https?://\S+", plain(source))))


def bare(text):
    """Lower case without accents: "Episode" and "Épisode" are the same name."""
    text = unicodedata.normalize("NFKD", plain(text).lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def missing(items, output):
    low = bare(output)
    return [t for t in items if bare(t) not in low]


def dropped_characters(names, output):
    """Names and @names whose special characters are gone: São -> So, @maha -> maha."""
    words = set(re.findall(r"[^\W_](?:[\w'-]*\w)?", plain(output)))
    lost = []
    for name in names:
        left = "".join(c for c in name if c.isascii() and c not in "@#")
        if left != name and len(left) > 1 and bare(name) not in bare(output) and left in words:
            lost.append(name)
    return lost


def wrong_terms(source, output):
    s, o = plain(source), plain(output)
    return [k for k, (en, fr) in GLOSSARY.items() if re.search(en, s, re.I) and not re.search(fr, o, re.I)]


def terms(source):
    return [k for k, (en, _) in GLOSSARY.items() if re.search(en, plain(source), re.I)]


def copied_english(source, output):
    """The longest run of words left in English (at least 4 words, 2 of them common English words)."""
    s, o = [t.lower() for t in tokens(source)], [t.lower() for t in tokens(output)]
    grams = {tuple(s[i:i + 4]) for i in range(len(s) - 3)}
    return [" ".join(o[i:i + 4]) for i in range(len(o) - 3)
            if tuple(o[i:i + 4]) in grams and sum(w in ENGLISH for w in o[i:i + 4]) >= 2]


def repeated(source, output):
    def most(text):
        t = [w.lower() for w in tokens(text)]
        grams = [tuple(t[i:i + 3]) for i in range(len(t) - 2)]
        return max((grams.count(g) for g in set(grams)), default=0)
    return most(output) >= 3 > most(source)


def sentences(text):
    return len(SENTENCE_END.findall(plain(text))) + 1


def order_agreement(output, reference):
    """Kendall's tau of the positions of the words found once in both texts. 1 means the same order."""
    a, b = [w.lower() for w in tokens(output)], [w.lower() for w in tokens(reference)]
    shared = [w for w in a if a.count(w) == 1 and b.count(w) == 1]
    if len(shared) < 5:
        return None
    place = [b.index(w) for w in shared]
    pairs = [(i, j) for i in range(len(place)) for j in range(i + 1, len(place))]
    good = sum(place[i] < place[j] for i, j in pairs)
    return 2 * good / len(pairs) - 1


def check(source, output, reference):
    """All checks of one sentence. Each value is the evidence: empty means that nothing was found."""
    s, o = plain(source), plain(output)
    neg_s, neg_o = NEG_EN.search(s), NEG_FR.search(o)
    ratio, tau = len(o) / max(1, len(s)), order_agreement(output, reference)
    return {
        "negation_lost": [neg_s.group(0)] if neg_s and not neg_o else [],
        "negation_added": [STRONG_FR.search(o).group(0)] if not neg_s and not WEAK_EN.search(s) and STRONG_FR.search(o) else [],
        "number_changed": lost_numbers(source, output),
        "name_changed": missing(kept_names(source, reference), output),
        "handle_or_link_changed": missing(handles(source), output),
        "characters_dropped": dropped_characters(special(source), output),
        "unusual_term": wrong_terms(source, output),
        "english_left": copied_english(source, output)[:1],
        "sentence_missing": [f"{sentences(s)} -> {sentences(o)}"] if sentences(o) < sentences(s) and ratio < 0.9 else [],
        "too_short": [round(ratio, 2)] if ratio < 0.65 else [],
        "too_long": [round(ratio, 2)] if ratio > 1.8 else [],
        "repetition": ["yes"] if repeated(source, output) else [],
        "other_word_order": [round(tau, 2)] if tau is not None and tau < 0.5 else [],
    }


def applies(source, reference):
    """Which checks can find something in this sentence. The rates are computed on these sentences."""
    s = plain(source)
    return {"negation_lost": bool(NEG_EN.search(s)), "negation_added": not NEG_EN.search(s) and not WEAK_EN.search(s),
            "number_changed": bool(numbers(source)), "name_changed": bool(kept_names(source, reference)),
            "handle_or_link_changed": bool(handles(source)), "unusual_term": bool(terms(source)),
            "characters_dropped": bool(special(source)),
            "sentence_missing": sentences(s) > 1}
