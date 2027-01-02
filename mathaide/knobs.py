"""Turning a visual's controls, and the view, by talking about them.

"double the number of rectangles", "move the point a little to the right",
"zoom in". A visual lists its `knobs` and `switches`. Only sentences made
entirely of words known here are acted on; anything else returns None and is
read as an ordinary request, so a new topic is never mistaken for a change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from mathaide.edits import N, SHIFT, VERBS, WAYS, _number, _plain, read_action
from mathaide.request import RequestError


@dataclass
class Knob:
    """One number a visual can change."""
    name: str
    words: str                       # how people refer to it
    get: Callable[[], float]
    put: Callable[[float], None]
    low: float = -np.inf
    high: float = np.inf
    whole: bool = False              # only whole numbers
    nudge: float | None = 1.0        # what "a bit more" adds; None changes it by half its size
    more: str = r"(?!)"              # words that raise this knob in particular...
    less: str = r"(?!)"              # ...and lower it
    late: bool = False               # when several are given, set this one after the others
    when: str = ""                   # only meant if the clause also has one of these


UP = (r"\b(more|increase\w*|raise|up|bigger|higher|larger|greater|right|forwards?|longer|wider|widen|extend|expand|add|extra|"
      r"additional|grow|boost|bump|adding|raising|another|crank|further|farther|stretch|lengthen|taller|thicker|deeper)\b")
DOWN = (r"\b(fewer|less|decrease\w*|reduce|lower|down|smaller|left|back|backwards?|shrink|drop|remove|subtract|shorter|shorten|cut|"
        r"take away|removing|lowering|narrower|narrow|thinner|lose)\b")
BIT = r"\b(little|bit|slightly|tad|touch|tiny|smidge)\b"
LOT = r"\b(lot|much|way|far)\b"
KNOWN = set("""
    set make change turn let lets put want give need get have should update adjust edit modify use try go take choose pick switch move shift
    slide nudge push drag pull bring place start keep raise raised increase increasing decrease decreasing reduce lower drop add remove subtract
    cut double doubled triple tripled quadruple halve halved twice thrice scale scaled multiply multiplied divide divided stretch shrink grow
    extend expand widen narrow lengthen shorten boost bump lose by to at of the a an its it in on with instead please can could would will you we i
    d s ll m re like now just also too then and even more less fewer extra additional little bit slightly tad touch tiny smidge lot much way far many
    as times factor percent value number amount count size up down left right forward forwards back backwards further farther closer away from
    same be is equal equals this that these those them they me us for current whole entire unit units so all max maximum min minimum possible
    most least only zero again over out bigger smaller larger higher greater longer shorter wider narrower was were had one ones some what if happens when
    another adding removing raising lowering moving going using were crank dial ramp jump set wide high low big small long large close thin keep
    better worse accurate finer
    """.split())
VIEW = r"\b(?:the |this )?(view|camera|screen|window|picture|graph|plot|axes|axis)\b"


def _clean(text: str) -> str:
    s = _plain(text)
    s = re.sub(rf"(?<![\w.])(-?\d+(?:\.\d+)?)? ?\*? ?\bpi\b(?: ?(?:/|over) ?(\d+))?",
               lambda m: f"{float(m[1] or 1) * np.pi / float(m[2] or 1):.10f}", s)
    s = re.sub(r"(\b(?:to|by|is|equals?|at) |= ?)(\d+(?:\.\d+)?)? ?\b(e|tau)\b(?! ?[-+*/^(])", lambda m: f"{m[1]}{float(m[2] or 1) * (np.e if m[3] == 'e' else 2 * np.pi):.10f}", s)
    s = re.sub(r"\bnegative (?=\d)", "-", s)
    return re.sub(r"\b(?:the )?origin\b", "0", s)


def _unknown(s: str, extra: str = "") -> bool:
    """True if any word isn't one we can account for."""
    s = re.sub(extra, " ", s) if extra else s
    s = re.sub(N, " ", s)
    return bool(re.search(r"[^a-z\s'=%,.?!-]", s)) or any(w not in KNOWN for w in re.findall(r"[a-z]+", s))


# ---- The view ---------------------------------------------------------------

def _view(s: str, visual) -> str | None:
    plane = visual.plane
    turns = hasattr(plane, "theta")
    size = _number(m[0]) if (m := re.search(N, s)) else None
    if re.search(r"\b(reset|restore)\b|\bback to normal\b", s) and re.search(VIEW + r"|\bzoom\b", s):
        plane.restore(visual.first_view)
        return "view reset"
    if re.search(r"\bzoom", s):
        if _unknown(s, rf"\bzoom(?:ed|ing)?\b|{VIEW}|\b(?:here|there|everything|point|dot|cent(?:er|re))\b"):
            return None
        out = bool(re.search(r"\bout\b", s))
        factor = size or (1.25 if re.search(BIT, s) else 4.0 if re.search(LOT, s) else 3.0 if re.search(r"\btriple|thrice", s) else 2.0)
        if "%" in s or "percent" in s:
            factor = 1 + factor / 100
        if not 0 < factor <= 1000:
            raise RequestError("I can't zoom by that much.")
        handle = getattr(visual, "handle", None)
        spot = handle.position if handle is not None and handle.position is not None else \
            ((plane.left + plane.right) / 2, (plane.bottom + plane.top) / 2)
        plane.zoom(factor if out else 1 / factor, spot)
        return f"zoomed {'out' if out else 'in'} {factor:g}x"
    if turns and (m := re.search(r"\b(?:look|view|see|show)\b.*\b(above|top|front|side|below|underneath)\b", s)):
        plane.theta.target, plane.phi.target = {"above": (0, 1), "top": (0, 1), "front": (0, 88), "side": (90, 88)}.get(m[1], (0, 179))
        return f"seen from {m[1]}"
    if not re.search(VIEW, s) and not re.search(r"\b(pan|scroll|look)\b", s):
        return None
    way = re.search(rf"\b({'|'.join(WAYS)})\b", s)
    if not re.search(SHIFT + r"|\b(pan|scroll|look|rotate|turn|spin|tilt|go)\b", s) or \
            _unknown(s, rf"{VIEW}|\b(?:pan|scroll|look|rotate|spin|tilt|degrees?|upwards|downwards|around)\b"):
        return None
    if turns:
        angle = size or (10 if re.search(BIT, s) else 180 if "around" in s else 30)
        axis, sign = WAYS[way[1]] if way else ("x", 1)
        if axis == "up":
            plane.phi.target = float(np.clip(plane.phi.target - sign * angle, 1, 179))
        else:
            plane.theta.target += sign * angle
        return f"view turned {angle:g} degrees"
    if not way:
        return None
    axis, sign = WAYS[way[1]]
    if re.search(r"\b(graph|plot|picture)\b", s):
        sign = -sign  # moving the graph right means looking further left
    span = plane.y1 - plane.y0 if axis == "up" else plane.x1 - plane.x0
    step = sign * (size if size is not None else span * (0.1 if re.search(BIT, s) else 0.25))
    xs, ys = (plane.x0, plane.x1), (plane.y0, plane.y1)
    if axis == "up":
        plane.look_at(xs, (ys[0] + step, ys[1] + step))
    else:
        plane.look_at((xs[0] + step, xs[1] + step), ys)
    return "view moved"


# ---- Knobs ------------------------------------------------------------------

class _Numbers:
    """What read_action needs to look numbers up."""
    @staticmethod
    def amount(text):
        return _number(text)


def _new_value(knob: Knob, rest: str, said: str, named: bool) -> tuple[float, bool] | None:
    """(the value asked for, whether it was given outright), or None if nothing was asked."""
    now = knob.get()
    rest = re.sub(r"\s+", " ", rest)
    if re.search(r"\b(as (?:many|much|high|large|big|far) as possible|max(?:imum)?|most)\b", rest) and np.isfinite(knob.high):
        return knob.high, False
    if re.search(r"\b(as (?:few|little|low|small|close) as possible|min(?:imum)?|least)\b", rest) and np.isfinite(knob.low):
        return knob.low, False
    counting = re.search(r"\b(number|amount|count) of\b", said)
    raised, lowered = not counting and re.search(knob.more, rest), not counting and re.search(knob.less, rest)
    if raised or lowered:
        sign = 1 if raised else -1
        rest = re.sub(r"\bcloser to -?[\d.]+", "closer", rest)
    else:
        down, up = re.search(DOWN, rest), re.search(UP, rest)
        sign = -1 if down and not re.search(r"\b(more|extra|right)\b", rest) else 1 if up else 0
        if re.search(r"\b(left|right)\b", rest):
            rest = rest.replace("by halve", "by 0.5")
    number = re.search(N, rest)
    if number is None:
        action = read_action(rest, False, _Numbers)
        if action and action.kind == "reset":
            return None
        if action and action.kind == "scale":
            return now * action.amount, False
        if not sign:
            return None
        size = 0.4 if re.search(BIT, said) else 2.0 if re.search(LOT, said) else 1.0
        if knob.nudge is None:
            if now == 0:
                return max(0.0, sign * 0.5), False
            return now * ((1 + 0.5 * size) if sign > 0 else 1 / (1 + size)), False
        if knob.whole and re.search(r"\b(?:a|an|another|single) (?!bit|little|lot|touch|tad|few|smidge)\w+", said) and not re.search(LOT, said):
            return now + sign, False  # "add another term"
        step = max(1, round(knob.nudge * size)) if knob.whole else knob.nudge * size
        return now + sign * step, False
    amount = _number(number[0])
    action = read_action(rest, False, _Numbers)
    if action and action.kind == "scale":
        return now * action.amount, False
    if sign and (re.search(rf"\bby {N}", rest) or re.search(rf"{N} (?:\w+ )?(?:more|less|fewer|extra|additional|further|farther|closer|units?|to the|longer|shorter|bigger|smaller|larger|taller|higher|lower|"
                 r"wider|narrower|thicker|thinner|deeper)\b", rest)
                 or re.search(rf"\b(?:add|remove|subtract|take away|drop|lose|cut)\b (?:(?!to\b|at\b)\w+ )?{N}", rest)
                 or (re.search(rf"\b(?:left|right|up|down)\b(?: \w+)? {N}|{N} (?:left|right|up|down)\b", rest) and not re.search(rf"\b(?:to|at|=) {N}", rest))):
        return now + sign * amount, False
    if re.search(rf"(?:\b(?:to|at|be|is|were|as|of|equals?|with|only|from)|=) {N}", rest) or re.search(VERBS + "|" + SHIFT + r"|\b(use|try|go|take|choose|pick|start|place|keep)\b", rest) \
            or (named and re.fullmatch(rf"[\s,]*{N}[\s,]*", rest)):
        if re.search(rf"\bby {N}", rest):
            return now + amount, False
        return amount, True
    return None


def _turn(knob: Knob, value: float, outright: bool) -> None:
    if not np.isfinite(value) or abs(value) > 1e6:
        raise RequestError("That number is too big to draw.")
    if knob.whole:
        if outright and value != round(value):
            raise RequestError(f"The {knob.name} has to be a whole number.")
        value = float(np.floor(value + 0.5))
    if not knob.low <= value <= knob.high:
        if outright:
            raise RequestError(f"The {knob.name} can be {knob.low:g} to {knob.high:g} here.")
        edge = min(max(value, knob.low), knob.high)
        if np.isclose(edge, knob.get()):
            raise RequestError(f"The {knob.name} is already as {'high' if value > edge else 'low'} as it goes: {edge:g}.")
        value = edge
    if not outright and np.isclose(value, knob.get()):
        raise RequestError(f"The {knob.name} is {value:g}, so that doesn't change it. Try setting it to a number.")
    knob.put(round(value, 9))


def _find(knobs: list[Knob], clause: str) -> tuple[Knob, str] | None:
    for knob in knobs:
        if (m := re.search(knob.words, clause)) and (not knob.when or re.search(knob.when, clause)):
            return knob, f"{clause[:m.start()]} {clause[m.end():]}"
    return None


def _carry_out(steps, visual) -> list[str]:
    done, waiting, before = [], [], None
    for thing, rest, context in steps:
        if rest is None:
            done.append(thing())
            continue
        # Read against the value as it is by now, so clauses build on each other.
        wanted = _new_value(thing, rest, *context)
        if wanted is None and before and not re.sub(r"\b(?:the|its|of|both|too|also|by)\b|\s", "", rest):
            wanted = _new_value(thing, *before)  # "double the radius and the height"
        if wanted is None:
            waiting.append(thing)  # "make the radius and height 3"
            continue
        for knob in [*waiting, thing]:
            old = knob.get()
            _turn(knob, *(_new_value(knob, rest, *context) if knob is not thing else wanted))
            visual.last_named = knob.name
            done.append(f"{knob.name}: {old:g} -> {knob.get():g}")
        waiting, before = [], (rest, *context)
    if waiting and done:
        raise RequestError(f"I followed part of that, but not what to do with the {waiting[0].name}.")
    return done


def apply_knobs(text: str, visual) -> list[str] | None:
    """Carry out a spoken change to the controls or the view; None if it isn't one."""
    s = _clean(text)
    if hasattr(visual, "tidy"):
        s = f" {visual.tidy(s).strip()} "
        earlier = visual.snapshot()
        if (note := visual.said(s)) is not None:
            visual.past = [*visual.past[-49:], earlier]
            return [note]
    # The view is undone like anything else; edits.py keeps its history as a dict.
    earlier = visual.snapshot() if hasattr(visual, "snapshot") else {"view": visual.plane.remember()}
    if (seen := _view(s, visual)) is not None:
        visual.past = [*visual.past[-49:], earlier]
        return [seen]
    if not hasattr(visual, "knobs"):
        return None
    if re.fullmatch(r"\s*(?:please )?(?:undo|go back|take that back|never ?mind)(?: that| it| please)*\s*", s):
        if not visual.past:
            raise RequestError("There's nothing to undo.")
        visual.restore(visual.past.pop())
        return ["undone"]
    if re.fullmatch(r"\s*(?:please )?(?:reset|start over|put .* back)(?: it| everything| this| all| the controls)*\s*", s):
        visual.past.append(visual.snapshot())
        visual.restore(visual.at_first)
        return ["reset"]

    knobs: list[Knob] = visual.knobs()
    steps = []
    last = next((k for k in knobs if k.name == visual.last_named), None)
    for clause in re.split(r"\s*(?:[,;]|\b(?:and then|then|and also|and|but|while)\b)\s*", s):
        if not clause.strip():
            continue
        clause = f" {clause} "
        flips = [(m, run) for pattern, run in visual.switches() if (m := re.search(pattern, clause))]
        if flips and not re.search(N, clause):
            m, run = flips[0]
            if _unknown(re.sub(r"\b(?:show|display|draw|see|find)\b(?! (?:me )?an? )", " ", f"{clause[:m.start()]} {clause[m.end():]}")):
                return None
            steps.append((run, None, None))
            continue
        found = _find(knobs, clause)
        named = found is not None
        if named:
            knob, rest = found
            rest = re.sub(rf"\bfrom {N} (?=to\b)", " ", rest)
        else:
            special = next((k for k in knobs if re.search(k.more, clause) or re.search(k.less, clause)), None)
            if re.fullmatch(rf"(?:\s|now|try|and|make it|how about|what about|,)*{N}\s*", clause) and re.search(r"[a-z]", clause) and not special:
                special = last or (knobs[0] if knobs else None)
                clause = f" to {re.search(N, clause)[0]} "
            knob, rest = special or (last if re.search(r"\bit\b", clause) or steps else None) or (knobs[0] if knobs else None), clause
            if knob is None or re.search(rf"\bfrom {N}", clause) or \
                    not (special or steps or re.search(r"\b(it|more|less|fewer)\b", clause) or re.search(SHIFT, clause)):
                return None
        if _unknown(rest, f"{knob.more}|{knob.less}"):
            return None
        steps.append((knob, rest, (clause, named)))
        last = knob
    if all(rest is not None and re.search(N, rest) for _, rest, _ in steps):
        steps.sort(key=lambda step: step[0].late)
    before = visual.snapshot()
    try:
        done = _carry_out(steps, visual)
    except RequestError:
        visual.restore(before)  # all of a request, or none of it
        names = [thing.name for thing, rest, _ in steps if rest is not None]
        if len(names) < 2 or len(set(names)) < len(names):
            raise
        try:  # "start at 4 and end at 6" only works if the end moves first
            done = _carry_out(steps[::-1], visual)
        except RequestError:
            visual.restore(before)
            raise
    if not done:
        return None
    visual.past = [*visual.past[-49:], before]
    visual.dirty = True
    return done
