"""The row in "stars and bars": where its bars are, and requests to add, move and remove them.

A row is the sizes of its groups, so (2, 1, 2) is **|*|**. A gap is how many stars are to
its left: 0 is before the first star, and n after the last.
"""
from __future__ import annotations

import re

from mathaide.request import RequestError

MOST_BARS = 7
ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
COUNTS = dict(a=1, an=1, another=1, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8)
BAR = r"(?:bars?|dividers?|separators?|lines?|walls?|partitions?|sticks?)"
STAR = r"(?:stars?|things?|items?|sweets|cand(?:y|ies)|balls?)"
MANY = r"(?:(?:a|an|another|the|some|1|one)(?: (?:new|more|extra|other))*|\d+(?: (?:new|more|extra|other))*|more|extra)"
END = r"(?:(?:very |far )?(?:right|end|back)(?: (?:end|side))?)"
START = r"(?:(?:very |far )?(?:left|start|beginning|front)(?: (?:end|side))?)"


def bars_of(row) -> list[int]:
    """The gap each bar is in."""
    bars, left = [], 0
    for size in row[:-1]:
        left += size
        bars.append(left)
    return bars


def row_of(bars, stars: int) -> tuple[int, ...]:
    edges = [0, *sorted(bars), stars]
    return tuple(int(b - a) for a, b in zip(edges, edges[1:]))


def fitted(row, stars: int, groups: int, least: int = 0) -> tuple[int, ...]:
    """The row changed as little as possible to have this many stars and groups."""
    row = list(row)
    while len(row) > groups:
        row[-2:] = [row[-2] + row[-1]]
    while len(row) < groups:  # a new bar goes in the middle of the largest group
        i = row.index(max(row))
        if row[i] > 1:
            row[i:i + 1] = [row[i] - row[i] // 2, row[i] // 2]
        else:
            row.append(0)
    row[-1] += max(0, stars - sum(row))
    for i in reversed(range(len(row))):
        row[i] -= min(row[i], sum(row) - stars)
    if least and stars >= groups:
        while 0 in row:
            row[row.index(max(row))] -= 1
            row[row.index(0)] += 1
    return tuple(row)


def check(row, least: int):
    if len(row) - 1 > MOST_BARS:
        raise RequestError(f"There's room for up to {MOST_BARS} bars.")
    if least and 0 in row:
        raise RequestError("Every group needs at least one star here. To allow empty ones, say: any number each")


def plain(s: str) -> str:
    """Counts and places as digits: "the second and third stars" is "the 2 and 3 stars"."""
    s = re.sub(r"[^\w+|, ]", " ", s.lower())
    for i, word in enumerate(ORDINALS):
        s = re.sub(rf"\b{word}\b", str(i + 1), s)
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", s)
    s = re.sub(r"\b(one|two|three|four|five|six|seven|eight)\b", lambda m: str(COUNTS[m[1]]), s)
    s = re.sub(r"\b(?:please|now|then|can you|could you|just|also|i want|i d like|let s|exactly|right (?=between|after|before|in\b))\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def gaps(s: str, stars: int) -> list[int] | None:
    """The gaps that words like "between the 2 and 3 stars" mean; None if they aren't about a place."""
    s = re.sub(r"\bstars? (?:number )?(?=\d)", "", s.strip())
    s = re.sub(rf"\b(?:the|of|number|{STAR}|1s)\b", " ", s) if not re.search(r"\bbetween (?:every|each|all)\b", s) else s
    s = re.sub(r"\s+", " ", s).strip()

    def star(word) -> int:
        i = stars if word == "last" else int(word)
        if not 1 <= i <= stars:
            raise RequestError(f"There {'is' if stars == 1 else 'are'} {stars} star{'' if stars == 1 else 's'} here.")
        return i

    if re.fullmatch(r"between (?:every|each|all)\b.*", s):
        return list(range(1, stars))
    if m := re.fullmatch(r"(?:in )?between (\d+|last) (?:and|to|,) ?(\d+|last)", s):
        a, b = sorted((star(m[1]), star(m[2])))
        if b - a != 1:
            raise RequestError("Those stars aren't next to each other. Try: add a bar after star 2")
        return [a]
    if m := re.fullmatch(r"(after 1|before last) (\d+)", s):  # the first three
        return [star(m[2]) if m[1] == "after 1" else stars - star(m[2])]
    if m := re.fullmatch(r"(?:in )?between (1|last) 2", s):  # the first two, the last two
        return [star("2") - 1 if m[1] == "1" else star("last") - 1]
    if m := re.fullmatch(r"(after|behind|following|(?:to )?right|before|in front|(?:to )?left) ((?:\d+|last)(?:(?: ?, ?| and |, and )(?:\d+|last))*)", s):
        back = int(bool(re.search("before|front|left", m[1])))
        return [star(word) - back for word in re.findall(r"\d+|last", m[2])]
    if m := re.fullmatch(r"in (\d+|last) (?:gap|space|place)|in (?:gap|space|place) (\d+)", s):
        g = stars - 1 if m[1] == "last" else int(m[1] or m[2])
        if not 1 <= g < stars:
            raise RequestError(f"There are {max(stars - 1, 0)} gaps between the stars.")
        return [g]
    if re.fullmatch(rf"(?:at|to|on|in|all way to)(?: all way to)? {START}", s):
        return [0]
    if re.fullmatch(rf"(?:at|to|on|in|all way to)(?: all way to)? {END}", s):
        return [stars]
    if re.fullmatch(r"(?:in|at|to|down) (?:middle|centre|center|half)", s):
        return [(stars + 1) // 2]
    return None


def change(request: str, row, least: int = 0) -> tuple[tuple[int, ...], str] | None:
    """(the new row, what was done), or None if the request isn't about the row."""
    s, stars, bars = plain(request), sum(row), bars_of(row)

    def done(new, note):
        check(new, least)
        return new, note

    def bar(word) -> int:
        """Which one "the 2 bar" or "the last bar" is."""
        if not bars:
            raise RequestError("There aren't any bars. Try: add a bar")
        i = len(bars) if word == "last" else int(word)
        if not 1 <= i <= len(bars):
            raise RequestError(f"There {'is 1 bar' if len(bars) == 1 else f'are {len(bars)} bars'} here.")
        return i - 1

    # Adding
    if m := re.fullmatch(rf"(?:add|insert|put|place|draw|drop|include|stick|give me|at|had)(?: in)?(?: ({MANY}))? {BAR}(?P<where> .+)?", s):
        many = int(re.match(r"\d+", m[1] or "1")[0]) if re.match(r"\d", m[1] or "1") else 1
        where = (m["where"] or "").strip()
        if not where or re.fullmatch(rf"(?:in )?(?:between|among|to|into|in)(?: (?:the|them|it|there|here|row|{STAR}))*|(?:here|there|too|as well)", where):
            if len(row) + many - 1 > MOST_BARS:
                raise RequestError(f"There's room for up to {MOST_BARS} bars.")
            if least and len(row) + many > stars:
                raise RequestError("There aren't enough stars for every group to get one. To allow empty groups, say: any number each")
            return done(fitted(row, stars, len(row) + many, least), "a bar added" if many == 1 else f"{many} bars added")
        spots = gaps(where, stars)
        if spots is None:
            return None
        if re.match(r"between (?:every|each|all)\b", where):
            return done(row_of(spots, stars), "a bar between every star")
        if len(spots) == 1:
            spots *= many
        return done(row_of([*bars, *spots], stars), "a bar added" if len(spots) == 1 else f"{len(spots)} bars added")
    # Removing
    if m := re.fullmatch(rf"(?:remove|delete|take(?: away| out| off)?|get rid of|erase|drop|clear)(?: (?P<which>.+?))? {BAR}(?: (?:away|out))?(?P<where> .+)?", s):
        which = re.sub(r"^(?:all\b ?)?(?:of\b ?)?(?:the\b ?)?", "", m["which"] or "").strip()
        everything = bool(re.match(r"(?:all|every|each)\b", m["which"] or "")) or not which and re.search(rf"\b(?:bars|dividers|separators|lines|walls|partitions|sticks)\b", s)
        if m["where"]:
            spots = gaps(m["where"], stars)
            if spots is None:
                return None
            left = list(bars)
            for g in spots:
                if g not in left:
                    raise RequestError("There's no bar there.")
                left.remove(g)
            return done(row_of(left, stars), "a bar removed")
        if everything:
            return done((stars,), "no bars")
        if n := re.fullmatch(r"(?:(last|1) )?(\d+)", which) if re.search(r"(?:s)\b", s[m.end("which"):]) else None:
            many = int(n[2])
            if many > len(bars):
                bar(many)
            return done(row_of(bars[many:] if n[1] == "1" else bars[:len(bars) - many], stars), f"{many} removed")
        if not (which == "last" or re.fullmatch(r"\d+", which) or which in ("", "a", "an", "another", "1 more", "one")):
            return None
        i = bar("last" if not which.isdigit() or re.search(r"\b(?:remove|delete) (?:1|one)\b", s) and not re.search(r"\bthe 1\b|\bfirst\b", request.lower()) else which)
        return done(row_of([*bars[:i], *bars[i + 1:]], stars), "a bar removed")
    # Moving
    if m := re.fullmatch(rf"(?:move|slide|shift|push|drag|nudge|put)(?: the)?(?: (\d+|last|only))? {BAR}(?: (\d+))?(?P<where> .+)", s):
        word = m[1] if m[1] and m[1] != "only" else m[2]
        where = f"{m[2] if m[1] and m[2] else ''}{m['where']}".strip()  # "the first bar 2 to the right"
        if word is None and len(bars) > 1:
            raise RequestError("Which bar? Try: move the second bar right")
        i = bar(word or 1)
        if n := re.fullmatch(rf"(?:over )?(?:(?:by )?(?:a|an|(\d+))(?: {STAR}| places?| spots?| steps?| gaps?)? )?(?:to )?(?:the )?(left|right)(?: (?:by )?(?:a|an|(\d+))(?: {STAR}| places?| spots?| steps?| gaps?)?| a (?:bit|little))?", where):
            to = bars[i] + int(n[1] or n[3] or 1) * (1 if n[2] == "right" else -1)
            if not 0 <= to <= stars:
                raise RequestError("It can't go any further that way.")
        elif (spots := gaps(where, stars)) and len(spots) == 1:
            to = spots[0]
        else:
            return None
        return done(row_of([*bars[:i], *bars[i + 1:], to], stars), "the bar moved")
    # How many
    lead = r"(?:(?:make|set|change|use|have|show|try|give)(?: me| it| that| this)? )?(?:with )?(?:the )?(?:number of )?"
    if m := re.fullmatch(rf"(?:{lead})(\d+) (?:{STAR}(?: ?,| and| with)* )(\d+) {BAR}", s):
        return done(fitted(row, int(m[1]), int(m[2]) + 1, least), f"{m[1]} stars, {m[2]} bars") if int(m[1]) <= 20 and int(m[2]) <= MOST_BARS and (not least or int(m[2]) < int(m[1])) else None
    if m := re.fullmatch(rf"{lead}(?:(\d+|no) {BAR}|{BAR} (?:to |= ?|be )?(\d+))", s):
        many = 0 if m[1] == "no" else int(m[1] or m[2])
        if many > MOST_BARS:
            raise RequestError(f"There's room for up to {MOST_BARS} bars.")
        if least and many + 1 > stars:
            raise RequestError("There aren't enough stars for every group to get one. To allow empty groups, say: any number each")
        return done(fitted(row, stars, many + 1, least), f"{many} bar{'' if many == 1 else 's'}")
    if m := re.fullmatch(rf"(?:(\d+|a|some) )?(more|fewer|less|extra) {BAR}", s):
        many = int(m[1]) if (m[1] or "").isdigit() else 1
        return change(f"{'add' if m[2] in ('more', 'extra') else 'remove the last'} {many} bars", row, least)
    # The groups themselves
    if m := re.fullmatch(r"(?:add|put|give) (?:(a|an|another|\d+)(?: more)? )?(?:stars?) (?:to|in|into) (?:the )?(?:(\d+|last) group|group (\d+))", s):
        return done(_moved(row, m[2] or m[3], int(m[1]) if (m[1] or "").isdigit() else 1), "stars added")
    if m := re.fullmatch(r"(?:remove|take|delete) (?:(a|an|\d+) )?(?:stars?) (?:from|out of) (?:the )?(?:(\d+|last) group|group (\d+))", s):
        return done(_moved(row, m[2] or m[3], -(int(m[1]) if (m[1] or "").isdigit() else 1)), "stars removed")
    if m := re.fullmatch(r"(make|set|show|split|use|try|change|groups of)?(?: me| it| them| this| the groups?| the row| the stars| groups)*(?: into| to| as| be| of)*(?: groups of)? ?(\d+(?:(?: ?[,+|] ?| and |, and | plus | in | )\d+)+)", s):
        new = tuple(int(v) for v in re.findall(r"\d+", m[2]))
        if m[1] or sum(new) == stars or re.search(r"[+|]", m[2]):
            if sum(new) > 20:
                raise RequestError("The number of stars can be 0 to 20 here.")
            return done(new, " + ".join(map(str, new)))
    return None


def _moved(row, which, by):
    i = len(row) - 1 if which == "last" else int(which) - 1
    if not 0 <= i < len(row):
        raise RequestError(f"There are {len(row)} groups here.")
    if row[i] + by < 0:
        raise RequestError(f"That group only has {row[i]}.")
    if sum(row) + by > 20:
        raise RequestError("The number of stars can be 0 to 20 here.")
    return (*row[:i], row[i] + by, *row[i + 1:])
