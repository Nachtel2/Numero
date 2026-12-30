"""Adding to what's on screen, and taking things away: "add another set", "remove cos x", "make it 4 sets".

read_change() works out what was asked for in general; each visual's `grown` turns that
into the settings of a bigger or smaller version of itself, or None if it's not for it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from mathaide.request import SMALL, RequestError

NTH = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())} | {"last": -1, "final": -1, "newest": -1, "latest": -1}
POLITE = r"(?:(?:please|can you|could you|now|then|and|also|just|let's|okay|ok) )*"
ADD = r"(?:add|include|insert|put in|throw in|append|overlay)(?: in| on)?"
REMOVE = r"(?:remove|delete|drop|take away|take out|take off|get rid of|lose|erase)"
# Said about marks, controls and views rather than about what the picture is of.
OTHERS = r"\b(?:points? (?:at|on|to)|boundar\w+|highlight\w*|labels?|markers?|tabs?|grid|axis|axes|error|mean|median|average|shading|drawings?|ink|to (?:it|the|both|all|every|each) .*\w|degrees?|terms?|rectangles?)\b"


@dataclass
class Change:
    verb: str             # "add", "remove" or "count"
    rest: str             # what's left once the verb and the kind of thing are taken off
    named: bool = False   # whether the kind of thing was said, as in "add a SET"
    many: int = 1
    nth: int | None = None

    @property
    def names(self) -> list[str]:
        return [n for n in (re.sub(r"^(?:the|a|an|some) ", "", part.strip(" \"'“”")) for part in re.split(r",\s*(?:and )?|\band\b|&", self.rest)) if n]


def read_change(request: str, nouns: str) -> Change | None:
    """`nouns` is a pattern for what the picture is made of, such as "sets?|circles?"."""
    s = re.sub(r"\s+", " ", request.lower().replace("−", "-")).strip(" .!?")
    s = re.sub(rf"\b({'|'.join(w for w in SMALL if w not in ('a', 'an'))})\b(?= (?:more|other|new|extra|{nouns})\b)", lambda m: str(SMALL[m[1]]), s)
    s = re.sub(r",? (?:please|too|as well|also)$", "", re.sub(r",? (?:please|too|as well|also)$", "", s))
    s = re.sub(r" (?:to|on|onto|in|from|off) (?:it|this|that|here|(?:the|this) (?:graph|plot|picture|diagram|chart|line|number line|plane|venn diagram))$", "", s)
    if m := re.fullmatch(rf"{POLITE}(?:(?:make|turn) (?:it|this|that|them)(?: into)?|use|have|with|show(?: me)?|i want|change (?:it|this) to|now)? ?(\d+) (?:{nouns})(?: (?:instead|now))?", s):
        return Change("count", "", True, int(m[1]))
    if m := re.fullmatch(rf"{POLITE}(?:{ADD})\b ?(.*)", s):
        verb, rest = "add", m[1]
    elif m := re.fullmatch(rf"{POLITE}(?:{REMOVE})\b ?(.*)", s):
        verb, rest = "remove", m[1]
    else:
        return None
    if re.search(OTHERS, rest):
        return None
    many, nth = 1, None
    if m := re.match(rf"(?:(?:a|an|the|1) )?({'|'.join(NTH)}|\d+(?:st|nd|rd|th))\b(?: (?:one$|(?={nouns})))?", rest):
        nth = NTH.get(m[1], int(re.sub(r"\D", "", m[1]) or 1) - 1)
        rest = rest[m.end():].strip()
    elif m := re.match(rf"(\d+)(?: (?:more|other|new|extra|different))+\b|(\d+)(?= (?:{nouns})\b)", rest):
        many, rest = int(m[1] or m[2]), rest[m.end():].strip()
    another = re.match(r"(?:(?:a|an|the|that|this|another|one|1|some)\b ?)?(?:(?:more|new|other|extra|different)\b ?)*(?:one$)?", rest)
    bare = another[0].strip() if another else ""
    after = rest[another.end():] if another else rest
    m = re.match(rf"(?:{nouns})(?![\w^])(?: (?:called|named|labell?ed|of|for|with|at|where|containing|=|:))*[ :]*", after)
    if m:
        return Change(verb, after[m.end():].strip(), True, many, nth)
    if not after:  # "add another", "remove the last one"
        return Change(verb, "", bool(bare) or nth is not None or many > 1, many, nth) if bare or nth is not None or many > 1 else None
    return Change(verb, after if bare in ("a", "an", "the", "") else rest, False, many, nth)


def keep_all_but(items: list, which: int | None, least: int, what: str) -> list:
    """Items without one of them, the last unless told otherwise."""
    i = -1 if which is None else which
    if not -len(items) <= i < len(items):
        raise RequestError(f"There {'is' if len(items) == 1 else 'are'} only {len(items)} {what} here.")
    if len(items) <= least:
        raise RequestError(f"It needs at least {least} {what}.")
    i %= len(items)
    return [*items[:i], *items[i + 1:]]


def room_for(have: int, more: int, most: int, what: str):
    if have + more > most:
        raise RequestError(f"I can show up to {most} {what} together.")


def numbers_in(text: str) -> list[float]:
    """Every number in some text, or [] if there's anything else in it."""
    found = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    if re.sub(r"-?\d+(?:\.\d+)?(?:/\d+)?|\band\b|[\s,()]", "", text):
        return []
    return [float(a) / float(b or 1) if float(b or 1) else np.inf for a, _, b in (n.partition("/") for n in found)]


FUNCTIONS = ["sin(x)", "cos(x)", "x^2/4", "x/2", "x^3/8 - x", "2 - x^2/3", "-x", "3sin(x/2)", "e^(-x^2)", "abs(x) - 2"]
RULES = ["x^2 + y^2 = 4", "x^2/9 + y^2 = 1", "x^2 - y^2 = 1", "x + y = 2", "x^2 + y^2 = 9", "x*y = 1"]
LIMITS = ["y > -2", "x < 3", "x > -3", "y < 3", "x + y < 4"]


def read_function(text: str):
    """Text as a function of x, or None."""
    found = parsed(f"plot {text}")
    return found.params.get("function") if found and found.kind == "plot" else None


def read_relations(text: str) -> list[tuple] | None:
    """Equations and inequalities in x and y, or None. Alone, some would be read as functions, so each is read beside another."""
    for beside in ("x^2 + y^2 = 1", "x^2 + y^2 < 1"):
        found = parsed(f"plot {text} and {beside}")
        if found and found.kind == "implicit" and len(found.params.get("relations", [])) > 1:
            return found.params["relations"][:-1]
    return None


def parsed(text: str):
    from mathaide.request import parse
    try:
        return parse(text)
    except RequestError:
        return None


def colour_index(text: str, count: int) -> int | None:
    """Which of them is "blue" or "the yellow curve", going by the order colours are given out."""
    words = ("blue", "yellow", "purple", "green", "red", "pink", "teal", "brown")
    m = re.match(rf"(?:the )?({'|'.join(words)})\b", text)
    return words.index(m[1]) if m and words.index(m[1]) < count else None
