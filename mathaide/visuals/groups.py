"""Two to five shapes at once; see mathaide/groups.py for how they fit together."""
from __future__ import annotations

import re

import numpy as np

from mathaide import style
from mathaide.groups import LETTERS, Group, plain_names, make_group, member_words
from mathaide.knobs import Knob
from mathaide.linked import Variable, brief, degrees
from mathaide.request import RequestError
from mathaide.shapes import BIGGEST, ShapeError
from mathaide.visuals.shapes import BIGGER, SMALLER, FlatShapes, SolidShapes, strip_units, turns_view

LOOKS = r"\b(?:tall|wide|high|long|deep|thick)\b"


class Together:
    """Talking about shapes in a group: "the circle's radius", "make the cone taller"."""
    subjects = {"shape", "group"}
    shape: Group

    def make(self, params):
        self.accept(params, "group", "inside")
        self.shape = make_group(params["group"], params["inside"])
        return {key: dim.value for key, dim in self.shape.dims.items()}

    def arrange(self):
        super().arrange()
        most = 7 if len(self.shape.members) < 4 else 6
        rows = [key for key, dim in self.shape.dims.items() if dim.length] if len(self.sliders) > most else list(self.sliders)
        rows = [key for key in rows if "corner" not in self.shape.dims[key].label] if len(rows) > most else rows
        for key, slider in self.sliders.items():  # the rest can still be asked for by name
            slider.hidden = key not in rows[:most]
            slider.height = 0.0 if slider.hidden else min(0.88, (3.9 if len(self.shape.members) < 4 else 3.5) / min(len(rows), most))

    def what(self):
        return "This"

    def carry_over(self):
        return {"group": self.shape.told, "inside": self.shape.inside}

    def step(self, dt):
        now = self.sizes()
        if now != self.settled:  # a slider was dragged
            after = self.shape.settle(self.settled, now, clamp=True)
            try:
                self.change(after)
            except RequestError:
                self.change(self.settled)
        super().step(dt)

    def _member_knobs(self, i, fitting=False):
        """(token, Dim or Measure, Knob) for each number of one member; `fitting` stops at the edge of the outer shape."""
        shape, name, letter = self.shape.members[i], self.shape.names[i], LETTERS[i]

        def put(change):
            def run(v):
                try:
                    d = self.sizes()
                    wanted = d | {f"{letter}{k}": x for k, x in (self.shape.of(i, d) | change(self.shape.of(i, d), v)).items()}
                    self.change(self.shape.settle(self.settled, wanted, clamp=True) if fitting else wanted)
                except ShapeError as error:
                    raise RequestError(str(error)) from error
            return run
        out = []
        for j, m in enumerate(shape.measures()):
            token = f"member{letter}measure{'abcdefghijklmnop'[j]}"
            out.append((token, m, Knob(f"{name} {self._word(m)}", rf"\b{token}\b", lambda m=m: m.get(self.shape.of(i, self.sizes())), put(m.put), 1e-3, m.high, nudge=None)))
        own = []
        for key, dim in shape.dims.items():
            token = f"member{letter}{key}"
            own.append((token, dim, Knob(f"{name} {key}", rf"\b{token}\b", lambda k=key: self.sliders[f"{letter}{k}"].target,
                                         put(lambda d, v, k=key: {k: v}), 0.01 if dim.length and dim.low > 0 else dim.low if not dim.length else -BIGGEST,
                                         BIGGEST if dim.length else 20, whole=not dim.length, nudge=None if dim.length and dim.low > 0 else 1.0,
                                         more=dim.more, less=dim.less)))
        both = own + out if shape.name == "polygon" else out + own
        token = f"member{letter}size"
        whole = Knob(f"{name} size", rf"\b{token}\b", lambda: 1.0, put(lambda d, v: shape.grown(d, v)), 1e-3, BIGGEST, nudge=None, more=BIGGER, less=SMALLER)
        return [*both, (token, None, whole)]

    def variables(self):
        """Each shape's area or volume, and the angles of triangles."""
        out = []
        for i in range(len(self.shape.members)):
            for _, m, knob in self._member_knobs(i, fitting=True):
                angle = getattr(m, "high", 0) == 180
                if m is not None and hasattr(m, "put") and (angle or re.fullmatch(r".* (?:area|volume)", knob.name) and "surface" not in knob.name):
                    label = f"{self.shape.names[i]} {m.label.split()[1]}" if angle else knob.name
                    out.append(Variable(label, knob.get, knob.put, *((1.0, 179.0, 1.0) if angle else (None, None, None)), signed=False, show=degrees if angle else brief))
        return out

    def knobs(self):
        everything = Knob("size", r"\b(?:the )?(?:whole |entire )?(?:size|everything|both|all)\b", lambda: 1.0,
                          lambda v: self.change(self.shape.grown(self.sizes(), v)), 1e-3, BIGGEST, nudge=None, more=BIGGER, less=SMALLER)
        return [everything, *(Knob(k.name, k.words, k.get, k.put, k.low, k.high, k.whole, k.nudge, k.more, k.less, late=self.shape.inside and i > 0)
                              for i in range(len(self.shape.members)) for _, _, k in self._member_knobs(i))]

    def tidy(self, s):
        """Swap every mention of a member's number for that number's own word."""
        s = strip_units(s)
        numbers = [self._member_knobs(i) for i in range(len(self.shape.members))]
        names = member_words(self.shape)
        for words, mine in zip(names, numbers):
            whole = mine[-1][0]
            for token, what, _ in mine[:-1]:
                s = re.sub(rf"(?:\bthe |\bits )?(?:{what.words})(?: of| on| for) (?:the )?(?:{words})", f" {token} ", s)
                s = re.sub(rf"(?:\bthe )?(?:{words})(?:'s?)? (?:{what.words})", f" {token} ", s)
            for token, what, _ in mine[:-1]:  # "make the cone taller", "make the cone 5 tall"
                if hasattr(what, "more") and what.more != r"(?!)":
                    s = re.sub(rf"(?:\bthe )?(?:{words})(?= [^,]*(?:{what.more}|{what.less}))(?! [^,]*\band\b[^,]*(?:{what.more}|{what.less}))", f" {token} ", s)
                    said = [w for w in ("tall", "wide", "high", "long", "deep", "thick") if re.search(what.words, w)]
                    if said:
                        s = re.sub(rf"(?:\bthe )?(?:{words})( [^,]*?)\b(?:{'|'.join(said)})\b", rf" {token}\1 ", s)
            s = re.sub(rf"(?:\bthe )?(?:{words})(?:'s? size)?", f" {whole} ", s)
        plain = "|".join({f"(?:{pattern})" for _, pattern in plain_names(self.shape)})
        if re.search(rf"\bthe (?:{plain})", s):
            raise RequestError(f"Which one do you mean, the {' or the '.join(self.shape.names)}?")
        if re.search(r"\b(?:move|shift|slide|push|rotate|turn|spin|flip)\b.*\bmember", s):
            raise RequestError("They move and turn together. Try: move them right by 2")
        if not self.shape.inside and "member" not in s and (m := re.search(r"\b(?:taller|shorter|wider|narrower|thinner|longer|thicker)\b", s)):
            raise RequestError(f"Which one should be {m[0]}, the {' or the '.join(self.shape.names)}?")
        # A size nobody was named for: the outer shape's if there is one, or the only one that has it.
        used = {}
        for i, mine in enumerate(numbers):
            for token, what, _ in mine[:-1]:
                if (m := re.search(rf"(?<!member)(?:\bthe |\bits )?(?:{what.words})", s)) and "member" not in m[0]:
                    used.setdefault(re.sub(r"^(?:the|its) ", "", m[0].strip()), []).append((i, token, what.words))
        for said, choices in used.items():
            owners = {i for i, _, _ in choices}
            if len(owners) > 1 and not self.shape.inside:
                raise RequestError(f"Whose {said}? Say, for example, the {self.shape.names[min(owners)]}'s {said}.")
            _, token, words = choices[0]
            s = re.sub(rf"(?:\bthe |\bits )?(?:{words})", f" {token} ", s)
        s = re.sub(r"\b(?:them both|both of them|both shapes|the shapes|them|everything)\b", "it", s)
        s = re.sub(r"\b(scale|enlarge|shrink|grow|expand) (?:it )?(?=by |$)", r"\1 the size ", s)
        s = re.sub(r"\bas (?:big|large)\b", "as", s)
        s = re.sub(r"\bit (?=(?:twice|half|bigger|smaller|larger|halve))", "the size " if not self.last_named or re.search(r"bigger|smaller|larger", s) else "it ", s)
        return re.sub(r"\s+", " ", s)


class FlatTogether(Together, FlatShapes):
    pass


class SolidTogether(Together, SolidShapes):
    def setup(self, params):
        super().setup(params)
        if not self.shape.inside:  # look along the row less, so they don't hide each other
            self.plane.theta.target = -12

    def tidy(self, s):
        return turns_view(super().tidy(s))
