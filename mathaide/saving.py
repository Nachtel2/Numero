"""Writing visuals to a file and making them again.

A save is JSON. What a visual was made from and what "undo" remembers about it are
turned into plain lists, and back. Reading only ever makes the kinds of thing listed
here, never runs anything from the file, so a save from someone else is safe to open.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import fields
from pathlib import Path

import numpy as np
import sympy as sp

from mathaide import marks as marking
from mathaide.ink import INKS, Line
from mathaide.pieces import Eased, EasedPoint
from mathaide.request import RequestError
from mathaide.targets import find_target

VERSION, ENDING, LAST = 1, ".numero", "Last session"
MARKS = {c.__name__: c for c in (marking.Highlight, marking.Dot, marking.Edge, marking.Focus, marking.Stretch)}
MATHS = {name: getattr(sp, name) for name in (
    "Add Mul Pow sin cos tan sec csc cot asin acos atan sinh cosh tanh asinh acosh atanh exp log Abs sign floor ceiling factorial conjugate re im arg "
    "Piecewise And Or Not Equality Unequality StrictLessThan LessThan StrictGreaterThan GreaterThan Min Max Heaviside Tuple Mod gamma").split()}
MATHS["ExprCondPair"] = sp.functions.elementary.piecewise.ExprCondPair
NUMBERS = {"pi": sp.pi, "E": sp.E, "I": sp.I, "oo": sp.oo, "-oo": -sp.oo, "zoo": sp.zoo, "nan": sp.nan, "true": sp.true, "false": sp.false}


class SaveError(ValueError):
    """The file can't be written or read; the message is shown to the user."""


# ---- Values -----------------------------------------------------------------

def encode_maths(e) -> list | str | dict:
    for name, constant in NUMBERS.items():
        if e == constant and type(e) is type(constant):
            return name
    if isinstance(e, sp.Symbol):
        return {"symbol": e.name, "real": e.is_real}
    if isinstance(e, sp.Rational):
        return {"ratio": [str(e.p), str(e.q)]}
    if isinstance(e, sp.Float):
        return {"float": repr(float(e))}
    name = type(e).__name__
    if name not in MATHS:
        raise SaveError(f"I can't save {name} yet.")
    return [name, *map(encode_maths, e.args)]


def decode_maths(made, depth: int = 0):
    if depth > 200:
        raise SaveError("That file isn't right.")
    if isinstance(made, str):
        return NUMBERS[made]
    if isinstance(made, dict):
        if "symbol" in made:
            return sp.Symbol(str(made["symbol"]), real=made["real"]) if made["real"] is not None else sp.Symbol(str(made["symbol"]))
        return sp.Rational(int(made["ratio"][0]), int(made["ratio"][1])) if "ratio" in made else sp.Float(float(made["float"]))
    # Unevaluated, so it comes back as it was written: x*x stays x*x, and a huge power isn't worked out.
    return MATHS[made[0]](*(decode_maths(part, depth + 1) for part in made[1:]), **({} if made[0] in ("Piecewise", "ExprCondPair", "Tuple") else {"evaluate": False}))


def named_things(visual) -> dict[int, list]:
    """The parts of a visual that its snapshots point at, and what to call them."""
    return {id(c): ["controls", i] for i, c in enumerate(visual.controls)} | {id(c): ["eased", i] for i, c in enumerate(visual.eased)}


def encode(value, names: dict | None = None):
    again = lambda v: encode(v, names)  # noqa: E731
    if names and id(value) in names:
        return {"~": "part", "v": names[id(value)]}
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, np.generic):
        return again(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else {"~": "float", "v": repr(value)}
    if isinstance(value, complex):
        return {"~": "complex", "v": [repr(value.real), repr(value.imag)]}
    if isinstance(value, sp.Basic):
        return {"~": "maths", "v": encode_maths(value)}
    if isinstance(value, np.ndarray):
        return {"~": "array", "v": again(value.tolist())}
    if isinstance(value, list):
        return [again(v) for v in value]
    if isinstance(value, (tuple, set, frozenset)):
        return {"~": "tuple" if isinstance(value, tuple) else "set", "v": [again(v) for v in value]}
    if isinstance(value, dict):
        return {"~": "dict", "v": [[again(k), again(v)] for k, v in value.items()]}
    raise SaveError(f"I can't save {type(value).__name__} yet.")


def decode(made, visual=None):
    again = lambda v: decode(v, visual)  # noqa: E731
    if isinstance(made, list):
        return [again(v) for v in made]
    if not isinstance(made, dict):
        return made
    kind, v = made["~"], made["v"]
    if kind == "part":
        return {"controls": visual.controls, "eased": visual.eased}[v[0]][v[1]]
    return {"float": float, "complex": lambda v: complex(float(v[0]), float(v[1])), "maths": decode_maths, "array": lambda v: np.array(again(v)),
            "tuple": lambda v: tuple(map(again, v)), "set": lambda v: set(map(again, v)), "dict": lambda v: {again(k): again(one) for k, one in v}}[kind](v)


# ---- Visuals ----------------------------------------------------------------

def kinds() -> dict[str, type]:
    from mathaide.visuals.base import Visual
    out, waiting = {}, [Visual]
    while waiting:
        cls = waiting.pop()
        out[cls.__name__] = cls
        waiting += cls.__subclasses__()
    return out


def settle(visual):
    """Finish every glide, as if it had been there for a while."""
    def finish(value):
        for one in value.parts if isinstance(value, EasedPoint) else [value]:
            if isinstance(one, Eased):
                one.value = one.target
    for value in [*visual.controls, *visual.eased, *visual.points_to_keep(), *getattr(visual.plane, "angles", [])]:
        finish(value)
    for control in visual.controls:
        control.draw()


def encode_ink(ink) -> list:
    return [{"colour": line.colour, "on_graph": line.on_graph, "points": np.round(line.points, 5).tolist()} for line in ink.lines]


def decode_ink(ink, made: list):
    ink.lines = [Line(one["colour"], np.array(one["points"], float).reshape(-1, 2), bool(one["on_graph"])) for one in made if one["colour"] in INKS]
    ink.changed = True


def settle_view(plane):
    for angle in getattr(plane, "angles", []):
        angle.value = angle.target


def encode_marks(visual) -> list:
    return [{"mark": type(m).__name__} | {f.name: encode(v.target if isinstance(v := getattr(m, f.name), Eased) else v) for f in fields(m) if f.name != "target"} for m in visual.markup.items]


def carry_marks(visual, made: list):
    """Put marks on a visual, except any whose place it doesn't have."""
    for one in made:
        cls = MARKS[one["mark"]]
        values = {f.name: decode(one[f.name]) for f in fields(cls) if f.name in one}
        if cls is marking.Highlight:
            values["target"] = find_target(visual, values["phrase"])
            if values["target"] is None:
                continue
        for name in ("x", "y", "at", "a", "b"):
            if cls in (marking.Dot, marking.Edge, marking.Focus) and values.get(name) is not None:
                values[name] = Eased(values[name])
        visual.markup.items.append(cls(**values))
    visual.markup.changed = True


def encode_visual(visual) -> dict:
    names = named_things(visual)
    # Pressing pause, or moving a dot along, isn't in every visual's undo history but is always in its controls.
    return {"kind": type(visual).__name__, "made_from": encode(visual.remake()), "controls": [encode((c.target, c.low, c.high) if hasattr(c, "target") else c.value) for c in visual.controls],
            "eased": [encode(e.target) for e in visual.eased], "kept": encode([e.target for e in visual.points_to_keep()]),
            "snapshot": encode(visual.snapshot(), names) if hasattr(visual, "snapshot") else None, "view": encode(visual.plane.remember()),
            "moment": {name: float(getattr(visual, name)) for name in ("clock", "now") if isinstance(getattr(visual, name, None), (int, float))},
            "marks": encode_marks(visual),
            "ink": encode_ink(visual.ink)}


def decode_visual(made: dict, prepare) -> object:
    """The visual again. `prepare` gives it what the stage gives every visual."""
    visual = kinds()[made["kind"]](decode(made["made_from"]))
    prepare(visual)
    if made["snapshot"] is not None:
        visual.restore(decode(made["snapshot"], visual))
    if len(made["eased"]) == len(visual.eased):
        for one, target in zip(visual.eased, map(decode, made["eased"])):
            one.set(target) if isinstance(one, EasedPoint) else setattr(one, "target", target)
    for one, target in zip(visual.points_to_keep(), decode(made["kept"])):
        one.set(target) if isinstance(one, EasedPoint) else setattr(one, "target", target)
    for control, saved in zip(visual.controls, map(decode, made["controls"])):
        if hasattr(control, "target"):
            control.target, control.low, control.high = saved
        else:
            control.value = saved
    visual.plane.restore(decode(made["view"]))
    settle(visual)
    for name, value in made["moment"].items():
        if name in ("clock", "now"):
            setattr(visual, name, float(value))
    visual.reveal, visual.dirty = 1.0, True
    visual.step(0.0)
    visual.plane.restore(decode(made["view"]))  # some views follow what's in them
    settle(visual)
    visual.dirty = True
    visual.step(0.0)
    carry_marks(visual, made["marks"])
    decode_ink(visual.ink, made["ink"])
    return visual


# ---- Files ------------------------------------------------------------------

def default_folder() -> Path:
    documents = Path.home() / "Documents"
    return (documents if documents.is_dir() else Path.home()) / "Numero"


def tidy_name(name: str) -> str:
    """A name that's allowed for a file on every system."""
    name = re.sub(r"\s+", " ", re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)).strip(" .")[:60].strip(" .")
    if name.lower().endswith(ENDING):
        name = name[:-len(ENDING)].strip(" .")
    if not name:
        raise SaveError("Give it a name first.")
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name.split(".")[0].strip()):
        raise SaveError(f"“{name}” can't be used as a name on Windows. Try another.")
    return name


def saves(folder: Path) -> list[Path]:
    """Every save, newest first."""
    try:
        return sorted((p for p in folder.glob(f"*{ENDING}") if p.is_file()), key=lambda p: -p.stat().st_mtime)
    except OSError:
        return []


def find_save(folder: Path, name: str) -> Path | None:
    digits = {word: str(n) for n, word in enumerate("zero one two three four five six seven eight nine ten".split())}  # "lesson one" is "Lesson 1"
    plain = lambda s: "".join(digits.get(w, w) for w in re.findall(r"[^\W_]+", s.lower()))  # noqa: E731
    wanted = plain(re.sub(rf"{re.escape(ENDING)}$", "", name.strip()))
    return next((p for p in saves(folder) if wanted and plain(p.stem) == wanted), None)


def write(path: Path, made: dict):
    """All of it or none of it: a full disk mustn't cost the old version."""
    whole = json.dumps({"app": "numero", "version": VERSION} | made, separators=(",", ":"), allow_nan=False)
    spare = path.with_name(path.name + ".part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        spare.write_text(whole, encoding="utf-8")
        os.replace(spare, path)
    except OSError as error:
        spare.unlink(missing_ok=True)
        raise SaveError(f"I couldn't save it: {error.strerror or error}.") from error


def read(path: Path) -> dict:
    try:
        made = json.loads(path.read_text(encoding="utf-8"))
        if made["app"] != "numero":
            raise ValueError
        if made["version"] > VERSION:
            raise SaveError("That was saved by a newer version of Numero.")
        return made
    except OSError as error:
        raise SaveError(f"I couldn't open it: {error.strerror or error}.") from error
    except SaveError:
        raise
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise SaveError(f"“{path.stem}” isn't a Numero save, or it's damaged.") from error
