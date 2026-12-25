"""Splits evidence into sentences. HaluEval often drops the space between them."""
import re

# a full stop after these does not end a sentence
SHORT_FORMS = r"(?:\b[A-Z]|\b(?:No|St|Mr|Mrs|Ms|Dr|Jr|Sr|vs|Lt|Col|Gen|Sgt|Capt|Prof|Rev|Mt|Ft|Inc|Ltd|Co|Corp|Vol|feat|ca|approx))\.$"


def split_sentences(text):
    sentences, start = [], 0
    for m in re.finditer(r'[.!?]["\')]*\s*(?=["\'(]*[A-Z0-9])', text):
        piece = text[start:m.end()].strip()
        joined_number = text[m.start() - 1:m.start()].isdigit() and text[m.end():m.end() + 1].isdigit()
        if re.search(SHORT_FORMS, piece) or joined_number:
            continue
        sentences.append(piece)
        start = m.end()
    rest = text[start:].strip()
    return sentences + [rest] if rest else sentences
