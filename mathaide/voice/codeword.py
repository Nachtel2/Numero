"""Was the program spoken to? Only what follows its codeword is meant for it."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from mathaide.voice.spoken import ASKING

# Real words that sound close to "Numero" and come up while teaching.
OTHER_WORDS = re.compile(r"numb(?:er(?:s|ed|ing)?)?|numer(?:al|ator|ic|ical|ically|ous|ation|ology|ologist|acy|ate|ated)s?")
ALIKE = 0.8  # "numo" is, "numbers" isn't


def sound(word: str) -> str:
    """Roughly how it sounds, so that "Pneumero" and "new merrow" are "numero"."""
    word = re.sub(r"[^a-z0-9]", "", word.lower())
    for spelled, sounds in ((r"^pn", "n"), (r"eu|ew|oo", "u"), (r"(.)\1", r"\1"), (r"ow$", "o")):
        word = re.sub(spelled, sounds, word)
    return word


def after_codeword(heard: str, codeword: str) -> tuple[str, str] | None:
    """What came before the codeword and what came after it, or None if it wasn't said.

    Written exactly, it counts anywhere. Speech models misspell names, so near
    misses count too, but only where someone would be called: as a sentence
    or a clause begins, perhaps after "hey".
    """
    exact = list(re.finditer(rf"\b{re.escape(codeword)}\b", heard, re.I))
    if exact:
        return heard[:exact[-1].start()], heard[exact[-1].end():].strip(" ,.!?;:-…")
    wanted = sound(codeword)
    for start in re.finditer(r"(?:^|[.,!?;:]\s)\W*(?:(?:hey|hi|okay|ok|so|now|and)\b[, ]*)*", heard, re.I):
        words = list(re.finditer(r"[\w']+", heard[start.end():]))[:3]
        if words and not OTHER_WORDS.fullmatch(first := words[0][0].lower()):  # run into the next word: "Numopolar graph"
            for cut in range(4, min(len(codeword) + 1, len(first) - 2)):
                if SequenceMatcher(None, sound(first[:cut]), wanted).ratio() >= ALIKE and first[0] == wanted[0] and not re.match(r"[aeiou]?ro", first[cut:]):
                    return heard[:start.end()], heard[start.end() + cut:].strip(" ,.!?;:-…")
        for count in range(1, len(words) + 1):
            said = "".join(w[0] for w in words[:count]).lower()
            if any(OTHER_WORDS.fullmatch(w[0].lower()) for w in words[:count]) or re.search(ASKING, said, re.X):
                break
            tries = [sound(said), sound(re.sub(r"^(?:hei|hey|hay|he|hi)(?=.{4})", "", said))]
            if max(SequenceMatcher(None, t, wanted).ratio() for t in tries) >= ALIKE:
                return heard[:start.end()], heard[start.end() + words[count - 1].end():].strip(" ,.!?;:-…")
    return None
