"""Change what's on screen by talking about it: "double j-hat", "set the z of v to 3".

A visual lists its `parts`: named groups of numbers. A request is split into
clauses, and each clause into which numbers it means (a list of cells) and what
to do to them. Anything that isn't clearly a change returns None, and is then
read as an ordinary request.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from mathaide.request import KINDS, SMALL, RequestError


@dataclass
class Part:
    """Some numbers that can be changed, e.g. a vector."""
    name: str
    get: Callable[[], np.ndarray]
    set: Callable[[np.ndarray], None]


Cells = list[tuple[str, int]]  # (part, which entry)

AXES = "xyz"
N = r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?(?![\w.]|\s*/)"
LIST = rf"[(\[<]?\s*{N}(?:(?:\s*,\s*(?:and\s+)?|\s+(?:and\s+)?){N})+\s*[)\]>]?"
AMOUNT = rf"(?:vec\d+_|{N})"
THING = r"(?:component|entry|entries|coordinate|coord|number|value|element|dimension|direction|part|slot|spot|term|position|axis)s?"
WHICH = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": -1, "final": -1,
         "top": 0, "middle": 1, "center": 1, "centre": 1, "bottom": -1, "left": 0, "right": -1, "1": 0, "2": 1, "3": 2}
ORDINAL = r"(first|1st|second|2nd|third|3rd|last|final)"
SPOKEN_HATS = {"i": r"(?:i|eye)", "j": r"(?:j|jay)", "k": r"(?:k|kay)"}
VERBS = r"\b(set|make|change|turn|let|put|want|give|need|get|have|should|update|adjust|edit|modify)\b"
ALL = (rf"\b(all|each|every|both|whole|entire)\b(?: of)?(?: the| its)?(?: \d\b)?(?: of)?(?: the| its)?(?: {THING}\b)?")


# ---- Reading numbers --------------------------------------------------------

def _plain(text: str) -> str:
    s = f" {text.lower().strip().rstrip('.?!')} "
    for hat, letter in (("î", "i-hat"), ("ĵ", "j-hat"), ("k̂", "k-hat"), ("î", "i-hat"), ("ĵ", "j-hat"), ("−", "-"), ("’", "'"), ("×", " times ")):
        s = s.replace(hat, letter)
    s = re.sub(rf"\b{ORDINAL} one\b", r"\1 entry", s)
    s = re.sub(r"\b(this|that|the|other) one\b", r"it", s)
    s = re.sub(r"\b(in half|half of|half as|by half)\b", lambda m: m[0].replace("half", "halve"), s)
    for word, digit in SMALL.items():
        s = re.sub(rf"\b{word}\b", digit, s)
    s = re.sub(r"\b(\d+) point (\d+)(?: (\d))?\b", lambda m: f"{m[1]}.{m[2]}{m[3] or ''}", s)
    s = re.sub(r"\b(\d+) and (?:a|1) half\b", r"\1.5", s)
    s = re.sub(r"\b(?:(?:a|1) )?half\b", "0.5", s)
    s = re.sub(r"\b(?:a|1) (third|quarter)\b", lambda m: {"third": "1/3", "quarter": "0.25"}[m[1]], s)
    s = re.sub(r"\b(?:negative|minus) (?=[\d.])", "-", s)
    return re.sub(r"\s+", " ", s)


def _number(text: str) -> float:
    top, _, bottom = text.partition("/")
    if bottom and float(bottom) == 0:
        raise RequestError("I can't divide by zero.")
    return float(top) / float(bottom or 1)


# ---- What a clause refers to ------------------------------------------------

class Reader:
    def __init__(self, visual):
        self.visual = visual
        self.parts: dict[str, Part] = visual.parts()
        self.grid: list[str] = visual.column_names()  # the parts that are a matrix's columns
        self.lists: list[np.ndarray] = []
        self.last: str | None = visual.last_named if visual.last_named in self.parts else None

    def size(self, part) -> int:
        return len(self.parts[part].get())

    def everything(self, part) -> Cells:
        return [(part, i) for i in range(self.size(part))]

    def need(self, part: str, said: str) -> str:
        if part not in self.parts:
            names = [p.name for p in self.parts.values() if len(p.get()) > 1]
            raise RequestError(f"There's no {said} here. You can change {', '.join(names[:-1])}{' or ' if names[1:] else ''}{names[-1]}.")
        return part

    def index(self, word: str, size: int, said: str) -> int:
        i = WHICH[word] if word in WHICH else AXES.index(word)
        if word in AXES and i >= size:
            raise RequestError(f"{said} has no {word}, only {' and '.join(AXES[:size])}.")
        if word == "middle" and size != 3 or i >= size:
            raise RequestError(f"{said} only has {size} number{'s' * (size != 1)}.")
        return i % size

    def targets(self, s: str) -> tuple[str, list[str], Cells]:
        """Take named arrows, and rows and entries of a matrix, out of a clause."""
        found: list[str] = []
        cells: Cells = []

        def take(pattern, use):
            nonlocal s
            s = re.sub(pattern, lambda m: (use(m), " ")[1], s)

        if self.grid:
            columns = self.grid
            tall = self.size(columns[0])

            def entry(row, column):
                j = self.index(column, len(columns), "Each row")
                cells.append((columns[j], self.index(row, tall, "Each column")))

            take(r"\brow (\d) ?,? ?(?:and )?column (\d)\b", lambda m: entry(m[1], m[2]))
            take(r"\bcolumn (\d) ?,? ?(?:and )?row (\d)\b", lambda m: entry(m[2], m[1]))
            take(r"\b(?:entry|element|a) ?_?\(?([1-3])(?: ?, ?| )?([1-3])\)?(?=\b|_)(?! ?vec)", lambda m: entry(m[1], m[2]))
            take(rf"\b(?:the )?(top|middle|bottom|cent(?:er|re))[ -]?(left|middle|cent(?:er|re)|right)\b(?: {THING}| corner)?",
                 lambda m: entry(m[1], m[2]))
            row = rf"\b(?:(?:the )?{ORDINAL[:-1]}|top|middle|bottom) row|row (\d))\b"
            take(row, lambda m: cells.extend((c, self.index(m[1] or m[2], tall, "Each column")) for c in columns))
            take(rf"\b(?:(?:the )?{ORDINAL[:-1]}|left|middle|right) column|column (\d))\b",
                 lambda m: found.append(columns[self.index(m[1] or m[2], len(columns), "This matrix")]))
            take(r"\b(?:the |this |that |all |each |every |both )*(?:\d )?(?:of the )?(?:columns?|rows|basis vectors|hats)\b(?! \d)", lambda m: found.extend(columns))
            take(r"\b(?:the |this |that )(?:whole |entire )?matrix(?: a)?\b|\bmatrix a\b",
                 lambda m: cells.extend((c, i) for i in range(tall) for c in columns))
        hats = self.visual.kind == "matrix"
        if hats:
            take(r"\b(?:a ?\*? ?b ?\*? ?v|a(?: times | of | \* ?| )?v|a ?\* ?v|matrix times v|transformed v(?:ector)?)\b"
                 r"|\b(?:the )?(?:result(?:ing vector|ant)?|output(?: vector)?|answer|image of v)\b|\b(?:the )?green (?:arrow|vector|1|line)\b",
                 lambda m: found.append(self.need("Av", "result")))
        for letter, sound in SPOKEN_HATS.items():
            def hat(m, letter=letter):
                found.append(self.need(letter, f"{letter}-hat"))
            take(rf"\b{sound}[ -]?(?:hats?|had|cap)\b(?: vector| arrow)?", hat)
            if hats and letter in self.parts:
                take(rf"(?<=\bof ){letter}\b|(?<=\bdouble ){letter}\b|(?<=\btriple ){letter}\b|(?<=\bhalve ){letter}\b|(?<=\bflip ){letter}\b"
                     + (rf"|\b{letter}\b(?! ?(?:want|need|would|'))" if letter != "i" else ""), hat)
        take(rf"\b{ORDINAL} basis vector\b", lambda m: found.append(self.need("ijk"[WHICH[m[1]]], f"{m[1]} basis vector")))
        colours = self.visual.colours
        take(r"\b(?:the )?(blue|yellow|purple|violet|green|pink)(?: (?:arrow|vector|1|line))?\b",
             lambda m: found.append(self.need(colours.get(m[1], ""), f"{m[1]} arrow")))
        pair = "u" in self.parts and "v" in self.parts
        if pair:
            names = [n for n in "uvwp" if n in self.parts]
            take(r"\b(?:(?:both|all|each|every|the|of) )+(?:\d )?(?:vectors?|arrows?)\b", lambda m: found.extend(names))
            take(r"\b(?:them(?: both| all)?|both(?: of them)?|all of them)\b(?! (?:the |of )*[xyzuvwp]\b)", lambda m: found.extend(names))
            take(rf"\b(?:the )?({ORDINAL[1:-1]}|fourth|4th) (?:vector|arrow)\b", lambda m: found.append(self.nth_vector(names, m[1])))
        take(rf"\b(?:the )?(?:input |original )?(?:vector |arrow )?(?<![\w-])([{'uvwp' if 'w' in self.parts else 'uv'}])(?:'s)?\b(?: vector\b)?",
             lambda m: found.append(self.need(m[1], f"vector {m[1]}")))
        if not pair:
            alone = "v" if hats else "u"
            take(r"\b(?:the|this|that|my|input|original) (?:input |original )?(?:vector|arrow)\b(?:'s)?|\b(?:vector|arrow)(?= (?:to|=))",
                 lambda m: found.append(alone))
        take(r"\b(?:scale|scalar|slider|coefficient|multiplier) ([a-d])\b|(?<=\bset )([a-d])\b|(?<=\bmake )([a-d])(?= -?[\d.]+ $)|(?<=\bchange )([a-d])(?= to\b)",
             lambda m: found.append(self.need("scale " + next(filter(None, m.groups())), "scale slider")))
        return s, found, cells

    @staticmethod
    def nth_vector(names, word) -> str:
        i = {"fourth": 3, "4th": 3}.get(word, WHICH.get(word, 0))
        if i >= len(names):
            raise RequestError(f"There are only {len(names)} vectors here.")
        return names[i]

    def components(self, s: str) -> tuple[str, list[str]]:
        words: list[str] = []

        def use(m):
            words.append(next(filter(None, m.groups())))
            return " "
        s = re.sub(rf"\b(?:the |its )?([xyz])(?:'s)?\b(?:[ -]?{THING}\b)?", use, s)
        s = re.sub(rf"\b(?:the |its )?{ORDINAL}\b(?: {THING}\b)?", use, s)
        s = re.sub(rf"\b(?:the |its )?(top|middle|bottom)\b(?: {THING}\b)?", use, s)
        s = re.sub(rf"\b{THING} ([123])\b", use, s)
        s = re.sub(r"\b(?:the |its )?(height|altitude)\b", lambda m: (words.append("up"), " ")[1], s)
        return s, words

    def pick(self, part: str, words: list[str]) -> Cells:
        size, name = self.size(part), self.parts[part].name
        if not words:
            return self.everything(part)
        return [(part, self.index("xyz"[max(size, 2) - 1] if w == "up" else w, size, name)) for w in words]

    def usual(self) -> str:
        """What "it", or a bare "z", means when nothing is named."""
        if self.last:
            return self.last
        if self.visual.kind == "matrix":
            return "v"
        if "v" in self.parts:
            names = [n for n in "uvwp" if n in self.parts]
            raise RequestError(f"Which vector do you mean, {', '.join(names[:-1])} or {names[-1]}?")
        return "u"

    # -- Numbers on the right-hand side

    def amount(self, text: str):
        if text.startswith("vec"):
            return self.lists[int(text[3:-1])]
        return _number(text)


# ---- What a clause does -----------------------------------------------------

@dataclass
class Action:
    kind: str
    amount: object = None
    axis: str = "z"


GROW = r"\b(multipl\w*|scale[sd]?|stretch\w*|expand\w*|enlarge\w*|grow|magnify|times|blow up)\b"
SHRINK = r"\b(shrink|shorten|compress|squash|squish|divide[sd]?|contract)\b"
MORE = r"\b(increase\w*|raise\w*|add|plus|bump|lift|nudge|boost|up)\b"
LESS = r"\b(decrease\w*|lower|reduce\w*|subtract|drop|take away|down)\b"
SHIFT = r"\b(move|shift|push|slide|nudge|drag|pull|bring)\b"
WAYS = {"up": ("up", 1), "upwards": ("up", 1), "higher": ("up", 1), "down": ("up", -1), "downwards": ("up", -1), "lower": ("up", -1),
        "right": ("x", 1), "left": ("x", -1), "back": ("y", 1), "backwards": ("y", 1), "forward": ("y", -1), "forwards": ("y", -1)}


def read_action(s: str, whole: bool, reader: Reader) -> Action | None:
    """`s` is a clause with its references removed; `whole` if it means an entire arrow."""
    def find(pattern):
        return re.search(pattern, s)

    def value(m, group=1):
        return reader.amount(m[group])

    first = find(rf"({AMOUNT})")
    if find(r"\breset\b|\brestore\b|\bback to (?:normal|the start|start|how|where|its|original)|\bput .*\bback\b"):
        return Action("reset")
    if (m := find(rf"({N}) ?(degrees?|deg\b|°|radians?)")) and find(r"\b(rotat\w*|turn|spin|swing)\b"):
        angle = value(m) if m[2].startswith("rad") else np.radians(value(m))
        clockwise = find(r"(?<!counter)(?<!counter-)(?<!counter )(?<!anti)(?<!anti-)\bclockwise\b")
        axis = find(r"axis_([xyz])")
        return Action("rotate", -angle if clockwise else angle, axis[1] if axis else "z")
    if find(r"\bnormali[sz]e|\bunit (?:vector|length)\b"):
        return Action("length", 1.0)
    if m := find(rf"({N}) ?(?:%|percent)"):
        part = value(m) / 100
        if find(MORE + r"|\b(bigger|longer|larger|more)\b"):
            return Action("scale", 1 + part)
        return Action("scale", 1 - part if find(LESS + "|" + SHRINK + r"|\b(smaller|shorter|less)\b") else part)
    if find(r"\bhalve[sd]?\b"):
        return Action("scale", 0.5)
    for pattern, factor in ((r"\b(double[sd]?|twice)\b", 2.0), (r"\b(triple[sd]?|thrice)\b", 3.0), (r"\bquadruple[sd]?\b", 4.0)):
        if find(pattern):
            return Action("scale", factor)

    longer, shorter = find(r"\b(longer|bigger|larger|taller|greater)\b"), find(r"\b(shorter|smaller)\b")
    factor = find(rf"\bfactor of ({N})") or find(rf"\b(?:{N[:0]})({N}) ?times\b") or find(rf"\btimes ({N})")
    grows, shrinks = find(GROW), find(SHRINK)
    if factor or ((grows or shrinks) and find(rf"\b(?:by|into) ({N})")):
        by = value(factor or find(rf"\b(?:by|into) ({N})"))
        if (shrinks or shorter or (factor and find(LESS))) and (abs(by) >= 1 or find(r"\bdivide")):
            if by == 0:
                raise RequestError("I can't divide by zero.")
            by = 1 / by
        return Action("scale", by)
    sized = find(r"\b(length|magnitude|size|norm)\b")
    if sized or find(rf"{N} (?:units? )?long\b") or (whole and (longer or shorter or find(r"\b(lengthen|extend)\b")) and first):
        if first is None:
            return None
        if find(rf"\bby {N}") or longer or shorter:
            return Action("lengthen", value(first) * (-1 if shorter or find(LESS) or shrinks else 1))
        return Action("length", value(first))
    if whole and (longer or grows or find(r"\b(lengthen|extend)\b")) and not first:
        return Action("scale", 1.5)
    if whole and (shorter or shrinks) and not first:
        return Action("scale", 1 / 1.5)
    if find(r"\b(flip\w*|negate\w*|revers\w+|opposite|mirror\w*|invert the sign|other way|(?:turn|spin)\b.*\baround|change the sign|switch the sign)\b"):
        return Action("scale", -1.0)
    if not first and (m := find(r"\b(negative|positive)\b")):
        return Action("sign", -1.0 if m[1] == "negative" else 1.0)
    if (find(r"\b(clear|remove|delete|eliminate|get rid of|erase)\b") and not whole) or find(r"\b0 out\b"):
        return Action("set", 0.0)
    if m := find(r"\b(?:point\w*|aim|face)\b.*?(?:axis_([xyz])|\b(up|upwards|down|downwards|left|right|back|backwards|forward|forwards)\b)"):
        way, sign = (m[1], 1) if m[1] else WAYS[m[2]]
        return Action("point", sign, way)

    onto = find(rf"(?:\bto(?: be)?|=|\bequals?(?: to)?|\bbe|\bis|\bas|\bat|\binto)\s*({AMOUNT})")
    adding = find(rf"\b(?:add|plus)\b.*?({AMOUNT})")
    if onto and not (adding and adding.start(1) < onto.start(1)) and not find(r"\bby\b"):
        return Action("set", value(onto))
    way = find(rf"\b({'|'.join(WAYS)})\b") if whole else None
    if whole and way and find(SHIFT) or (whole and find(r"\b(raise|lift|lower|drop)\b") and first is not None):
        axis, sign = WAYS[way[1]] if way else ("up", -1 if find(r"\b(lower|drop)\b") else 1)
        return Action("shift", sign * (value(first) if first else 1.0), axis)
    more, less = find(MORE) or longer or find(r"\b(more|higher)\b"), find(LESS) or shorter or find(r"\bless\b")
    if more or less or (find(VERBS + "|" + SHIFT) and find(rf"\bby ({AMOUNT})")):
        if first is None and (whole or find(r"\b(add|plus|subtract)\b")):
            return None
        return Action("add", (value(first) if first else 1.0) * (-1 if less else 1))
    if first and (find(VERBS) or re.fullmatch(rf"(?:\s|:|\bof\b|\bthe\b)*{AMOUNT}\s*", s)):
        return Action("set", value(first))
    return None


# ---- Carrying it out --------------------------------------------------------

def change(reader: Reader, cells: Cells, action: Action, all_said: bool):
    visual, cells = reader.visual, list(dict.fromkeys(cells))
    groups = {part: [i for p, i in cells if p == part] for part, _ in cells}
    # Lengths and turns belong to one arrow at a time; so does a whole vector of new values.
    each_alone = action.kind in ("length", "lengthen", "rotate", "point", "shift", "reset") or (
        np.ndim(action.amount) and len(groups) > 1 and all(len(g) == len(action.amount) for g in groups.values()) and len(cells) != len(action.amount))
    for bunch in ([[(p, i) for i in g] for p, g in groups.items()] if each_alone else [cells]):
        now = np.array([reader.parts[p].get()[i] for p, i in bunch], float)
        new = _worked_out(reader, bunch, now, action, all_said)
        for part in dict.fromkeys(p for p, _ in bunch):
            values = np.array(reader.parts[part].get(), float)
            for (p, i), value in zip(bunch, new):
                if p == part:
                    values[i] = value
            if not np.isfinite(values).all() or np.abs(values).max() > 1e4:
                raise RequestError("That number is too big to draw.")
            reader.parts[part].set(np.round(values, 10))


def _worked_out(reader, cells, now, action, all_said) -> np.ndarray:
    kind, amount, part = action.kind, action.amount, cells[0][0]
    name = reader.parts[part].name
    if np.ndim(amount) and len(amount) != len(now):
        raise RequestError(f"That's {len(now)} number{'s' * (len(now) != 1)} to change, but I heard {len(amount)}.")
    if kind == "set":
        if not np.ndim(amount) and len(now) == reader.size(part) > 1 and amount != 0 and not all_said \
                and len({p for p, _ in cells}) == 1:
            example = ", ".join("123"[:len(now)])
            raise RequestError(f"Which number of {name}? Say, for example, the {AXES[len(now) - 1]} of {name}, or give all {len(now)}: ({example}).")
        return np.zeros(len(now)) + amount
    if kind == "scale":
        return now * amount
    if kind == "add":
        return now + amount
    if kind == "sign":
        return amount * np.abs(now)
    if kind == "reset":
        original = reader.visual.at_first[part]
        return np.array([original[i] for _, i in cells])
    if kind == "shift":
        up = len(now) - 1 if action.axis == "up" else AXES.index(action.axis)
        if up >= len(now):
            raise RequestError(f"{name} only has {len(now)} numbers.")
        return now + amount * np.eye(len(now))[up]
    length = np.linalg.norm(now)
    if kind == "point":
        up = len(now) - 1 if action.axis == "up" else AXES.index(action.axis)
        if up >= len(now):
            raise RequestError(f"{name} only has {len(now)} numbers.")
        return amount * (length or 1.0) * np.eye(len(now))[up]
    if kind in ("length", "lengthen"):
        if length == 0:
            raise RequestError(f"{name} is zero, so it has no direction to stretch in.")
        return now / length * max(0.0, amount if kind == "length" else length + amount)
    if len(now) < 2:
        raise RequestError(f"{name} can't be turned.")
    axis = AXES.index(action.axis) if len(now) == 3 else 2
    a, b = (axis + 1) % 3, (axis + 2) % 3
    out = now.copy()
    out[a] = now[a] * np.cos(amount) - now[b] * np.sin(amount)
    out[b] = now[a] * np.sin(amount) + now[b] * np.cos(amount)
    return out


# ---- Whole requests ---------------------------------------------------------

def _elsewhere(s: str) -> bool:
    """True for requests about some other visual, or a brand new one."""
    if re.search(r"\[\s*\[|\b\d ?x ?\d\b|\b\d ?-?d\b|\bx ?\^|\b(inverse|transpose|eigen\w*|another|show me|(?:dot|cross) products?|project\w*|combin\w+|angle between)\b", s):
        return True
    return any(re.search(pattern, s) for kind, pattern in KINDS if kind not in ("matrix", "vector"))


def apply_edits(text: str, visual) -> list[str] | None:
    """Carry out a spoken change. Returns what changed, or None if it isn't one."""
    s = _plain(text)
    if re.fullmatch(r"\s*(?:please )?(?:undo|go back|take that back|never ?mind)(?: that| it| please)*\s*", s):
        if not visual.past:
            raise RequestError("There's nothing to undo.")
        earlier = visual.past.pop()
        if "view" in earlier:
            visual.plane.restore(earlier["view"])
            visual.dirty = True
            return ["view put back"]
        for name, values in earlier.items():
            visual.parts()[name].set(values)
        visual.after_edit()
        return ["undone"]
    if _elsewhere(s):
        return None
    reader = Reader(visual)
    before = {name: np.array(p.get(), float) for name, p in reader.parts.items() if name != "Av"}
    try:
        done = _carry_out(s, reader)
    except RequestError:
        for name, values in before.items():  # all of a request, or none of it
            reader.parts[name].set(values)
        raise
    if not done:
        return None
    visual.past = [*visual.past[-49:], before]
    visual.last_named = reader.last
    visual.after_edit()
    return [f"{reader.parts[n].name}: {_show(old)} -> {_show(reader.parts[n].get())}"
            for n, old in before.items() if not np.allclose(old, reader.parts[n].get())] or ["no difference"]


def _show(values) -> str:
    return "(" + ", ".join(f"{v:g}" for v in np.round(values, 4)) + ")"


def _carry_out(s: str, reader: Reader) -> bool:
    if re.search(r"\b(rotat\w*|turn|spin|swing)\b", s):
        s = re.sub(r"\b(?:about|around|on) (?:the )?([xyz])[ -]?axis\b", r" axis_\1 ", s)
    if re.search(r"\b(?:point\w*|aim|face)\b", s):
        s = re.sub(r"\b(?:along|in|on|down|towards?|to) (?:the )?(?:positive )?([xyz])(?:[ -]?(?:axis|direction))?\b", r" axis_\1 ", s)
    # "v sub z", "v_z" and "vz" all mean the z of v
    s = re.sub(r"\b([uvwp])(?:_| sub |_\{)?([xyz])\b\}?", r" \2 of \1 ", s)
    s = re.sub(r"\b([uvwp])(?:_| sub )([123])\b", lambda m: f" {AXES[int(m[2]) - 1]} of {m[1]} ", s)
    s = re.sub(r"\b(?:entry|element) (\d) (\d)\b", r"row \1 column \2", s)

    def keep(m):
        reader.lists.append(np.array([_number(n) for n in re.findall(N, m[0])]))
        return f" vec{len(reader.lists) - 1}_ "
    s = re.sub(LIST, keep, s)

    if m := re.match(r"(.*?)\b(?:swap|switch|exchange|interchange|trade)\b(.+?)\b(?:and|with|for)\b(.+)", s):
        return _swap(reader, m[2], m[3])
    if m := re.match(r"(.*?)(\b(?:to be|to|equal to|equals?|same as|into|like|match|from)\b|=)(.*)", s):
        if _copy(reader, m[1], m[2], m[3]):
            return True

    waiting: list[tuple[list[str], Cells, list[str]]] = []  # named, but not yet told what to do
    previous: Action | None = None
    did = False
    for clause in re.split(r"\s*(?:[,;]|\b(?:and then|then|and also|and|but|while)\b)\s*", s):
        if not clause.strip():
            continue
        rest, parts, cells = reader.targets(f" {clause} ")
        rest = re.sub(r"\b(?:it|them|its|that|this)\b", "it", rest)
        rest, words = reader.components(rest) if "axis_" not in rest else (rest, [])
        all_said = bool(re.search(ALL, rest))
        whole = not words and not cells
        action = read_action(re.sub(ALL, " ", rest), whole, reader)
        named = bool(parts or cells or words or re.search(r"\b(it|length|magnitude)\b", rest))
        if action is None and named and previous:
            if (m := re.search(rf"\b({AMOUNT}) (?:to|from)\b", rest)) and previous.kind == "add":
                action = Action("add", reader.amount(m[1]) * np.sign(previous.amount))
            elif re.fullmatch(r"[\sa]*(?:(?:the|of|to|both|it|by|also|too|for|from)\s+)*", rest + " "):
                action = previous  # "double i-hat and j-hat"
        if action is None:
            if named:
                waiting.append((parts, cells, words))
            if (parts or words) and re.search(r"\b(set|change|increase|decrease|scale|multiply)\b", rest) and not re.search(r"\d", rest) \
                    and clause.strip() == s.strip():
                raise RequestError("Change it to what? Try: set the x of " + reader.parts[parts[0] if parts else reader.usual()].name + " to 2")
            continue
        if not named and not waiting:
            if not (previous and reader.last):
                return did
        waiting.append((parts, cells, words))
        # "x and y of v": names without a vector belong to the one mentioned with them
        shared = next((p[0] for p, _, _ in reversed(waiting) if p), None)
        chosen: Cells = []
        for parts_, cells_, words_ in waiting:
            if cells_ and words_ and not parts_:
                raise RequestError("I'm not sure which number you mean.")
            chosen += cells_
            if parts_ or words_ or not cells_:
                if not parts_ and not words_ and len(waiting) > 1:
                    continue
                for part in parts_ or [shared or reader.usual()]:
                    chosen += reader.pick(part, words_)
        waiting = []
        change(reader, chosen, action, all_said)
        previous, did = action, True
        reader.last = chosen[-1][0] if len({p for p, _ in chosen}) == 1 else reader.last
    return did


def _refer(reader: Reader, text: str, fallback: str | None = None) -> Cells:
    rest, parts, cells = reader.targets(f" {text} ")
    _, words = reader.components(rest)
    if not parts and (words or re.search(r"\bit\b", rest)):
        parts = [fallback or reader.usual()]
    return cells + [c for p in parts for c in reader.pick(p, words)]


def _swap(reader, a, b) -> bool:
    owner = next(iter(reader.targets(f" {b} ")[1]), None)  # "swap the x and z of v"
    one, two = _refer(reader, a, owner), _refer(reader, b, owner)
    if not one or not two:
        return False
    if len(one) != len(two):
        raise RequestError("Those two aren't the same size, so I can't swap them.")
    old = [reader.parts[p].get()[i] for p, i in one + two]
    change(reader, one + two, Action("set", np.array(old[len(one):] + old[:len(one)])), True)
    return True


def _copy(reader, left, link, right) -> bool:
    """ "make v equal to i-hat", "add i-hat to v"."""
    source_text = re.sub(r"\btimes\b", "", right)
    if re.search(r"\bby\b", right) or "axis_" in left + right:
        return False
    onto, given = _refer(reader, left), _refer(reader, source_text)
    if not onto or not given or re.search(AMOUNT, re.sub(r"\b(row|column) \d", "", left)) or re.search(AMOUNT, re.sub(r"\b(row|column) \d", "", right)):
        return False
    adding = re.search(r"\badd\b", left)
    taking = link == "from" and re.search(r"\b(subtract|take)\b", left)
    if adding or taking:
        onto, given = given, onto
    elif link in ("to", "from") and not re.search(VERBS + r"|\bmove\b", left):
        return False
    if len(onto) != len(given):
        raise RequestError("Those two aren't the same size.")
    values = np.array([reader.parts[p].get()[i] for p, i in given])
    change(reader, onto, Action("add", -values if taking else values) if adding or taking else Action("set", values), True)
    reader.last = onto[-1][0]
    return True
