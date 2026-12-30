"""The marker and the eraser: drawing by hand over a visual.

A stroke drawn on a flat graph is kept in the graph's coordinates, so it stays
with the curve when the view moves. Anywhere else it's kept where it is on the
screen. Every stroke of one colour is a single manim VMobject.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from mathaide import style
from mathaide.pieces import Fill, Plane, Stroke, circle, corners, rectangle

INKS = ("red", "yellow", "green", "blue", "white")
SPACING = 0.05   # between a stroke's points, in screen units
RUBBER = 0.2     # the eraser's radius
WIDTH = 6
TOP = 900        # above every visual, below the messages


@dataclass(frozen=True, eq=False)
class Line:
    colour: str
    points: np.ndarray      # (n, 2)
    on_graph: bool = False  # in the graph's coordinates rather than the screen's


def spaced(points) -> np.ndarray:
    """The same line with points close together, so that it can be rubbed out bit by bit."""
    points = np.asarray(points, float)
    steps = np.hypot(*np.diff(points, axis=0).T)
    points = points[np.r_[True, steps > 1e-9]]
    if len(points) < 2:
        return points
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    at = np.linspace(0, along[-1], max(2, int(np.ceil(along[-1] / SPACING)) + 1))
    return np.column_stack([np.interp(at, along, points[:, k]) for k in (0, 1)])


def smooth(points) -> np.ndarray:
    """A curve through a hand-drawn line: it bends at the points and passes between them."""
    if len(points) < 3:
        return circle(points[0], 0.02) if len(points) == 1 or np.hypot(*(points[-1] - points[0])) < 0.04 else corners(points)
    middles = (points[:-1] + points[1:]) / 2
    anchors = np.vstack([points[:1], middles[1:-1], points[-1:]])
    out = np.zeros((2 * len(anchors) - 1, 3))
    out[0::2, :2] = anchors
    out[1::2, :2] = points[1:-1]
    return out


def runs(keep) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(keep, int), [0]])))
    return list(zip(edges[0::2], edges[1::2]))


class Ink:
    """Everything drawn by hand on one visual."""

    def __init__(self, plane=None):
        self.plane = plane if isinstance(plane, Plane) else None
        self.lines: list[Line] = []
        self.pieces = {c: Stroke(style.COLOURS[c], WIDTH) for c in INKS}
        self.live = Stroke(style.COLOURS[INKS[0]], WIDTH)
        self.drawing: list | None = None
        self.colour = INKS[0]
        self.changed, self.view = True, None
        self.mobjects = [*self.pieces.values(), self.live]
        for i, piece in enumerate(self.mobjects):
            piece.set_z_index(TOP + i)
            piece.fix_in_frame()

    def begin(self, point, colour):
        self.drawing, self.colour = [np.array(point[:2], float)], colour
        self.live.set_stroke(style.COLOURS[colour])
        self.changed = True

    def extend(self, point):
        point = np.array(point[:2], float)
        if self.drawing is not None and np.hypot(*(point - self.drawing[-1])) > 0.015:
            self.drawing.append(point)
            self.changed = True

    def finish(self):
        if self.drawing is None:
            return
        points, plane = spaced(self.drawing), self.plane
        self.drawing = None
        on_graph = plane is not None and all(plane.contains(p) for p in points)
        if on_graph:
            points = np.column_stack(plane.to_maths(points.T))
        self.lines = [*self.lines, Line(self.colour, points, on_graph)]
        self.changed = True

    def shown(self, line) -> np.ndarray:
        return self.plane.to_screen(*line.points.T) if line.on_graph else line.points

    def rub(self, start, end):
        """Take away whatever lies near the way from start to end."""
        start, end = np.array(start[:2], float), np.array(end[:2], float)
        way = end - start
        kept, touched = [], False
        for line in self.lines:
            points = self.shown(line)
            along = np.clip((points - start) @ way / max(way @ way, 1e-12), 0, 1)
            keep = np.hypot(*(points - start - along[:, None] * way).T) > RUBBER
            if keep.all():
                kept.append(line)
                continue
            touched = True
            kept += [Line(line.colour, line.points[a:b], line.on_graph) for a, b in runs(keep) if b - a > 2]
        if touched:
            self.lines, self.changed = kept, True

    def touches(self, start, end) -> bool:
        before = self.lines, self.changed
        self.rub(start, end)
        touched = self.lines is not before[0]
        self.lines, self.changed = before
        return touched

    def step(self):
        view = self.plane.remember() if self.plane else None
        if not self.changed and view == self.view:
            return
        if self.lines or self.changed:
            drawn = {c: [] for c in INKS}
            for line in self.lines:
                points = self.shown(line)
                if not line.on_graph:
                    drawn[line.colour].append(smooth(points))
                    continue
                p = self.plane  # cut it where the graph's box ends
                inside = (points[:, 0] >= p.left) & (points[:, 0] <= p.right) & (points[:, 1] >= p.bottom) & (points[:, 1] <= p.top)
                drawn[line.colour] += [smooth(points[a:b]) for a, b in runs(inside) if b - a > 1 or len(points) == 1]
            for colour, piece in self.pieces.items():
                if drawn[colour] or len(piece.get_points()):
                    piece.draw(*drawn[colour])
        self.live.draw(*([smooth(np.array(self.drawing))] if self.drawing else []))
        self.changed, self.view = False, view


# ---- Choosing a tool --------------------------------------------------------

class Toolbar:
    """The pointer, marker and eraser, in a row at the top of the window."""
    HALF, GAP = 0.15, 0.37

    def __init__(self):
        self.tool, self.colour = "pointer", INKS[0]
        names = ["pointer", "marker", "eraser", *INKS, "clear"]
        left = -2.05
        self.places = {name: np.array([left + self.GAP * i + (0.12 if i > 2 else 0) + (0.12 if name == "clear" else 0), style.TITLE_Y + 0.09]) for i, name in enumerate(names)}
        self.back = Fill(style.PANEL)
        self.chosen = Fill(style.AXIS)
        self.icons = Fill(style.INK)
        self.outlines = Stroke(style.INK, 2)
        self.swatches = [Fill(style.COLOURS[c]) for c in INKS]
        self.rubber = Stroke(style.INK, 2)   # follows the mouse
        self.mouse = None
        self.mobjects = [self.back, self.chosen, self.icons, self.outlines, *self.swatches, self.rubber]
        for i, piece in enumerate(self.mobjects):
            piece.set_z_index(TOP + 20 + i)
            piece.fix_in_frame()
        for name, swatch in zip(INKS, self.swatches):
            swatch.draw(circle(self.places[name], 0.09))
        first, last = self.places["pointer"], self.places["clear"]
        self.back.draw(rectangle(first[0] - 0.22, last[0] + 0.22, first[1] - 0.2, first[1] + 0.2))
        self._icons()
        self.draw()

    def _icons(self):
        def at(name, points):
            return corners(self.places[name] + 0.1 * np.array(points, float))
        arrow = at("pointer", [(-0.6, 1), (-0.6, -0.8), (-0.15, -0.4), (0.15, -1.1), (0.45, -0.95), (0.15, -0.3), (0.7, -0.25), (-0.6, 1)])
        pen = [at("marker", [(-1, -1), (-0.75, -0.3), (0.55, 1), (1, 0.55), (-0.3, -0.75), (-1, -1)])]
        eraser = [at("eraser", [(-1, -0.3), (0.2, 0.9), (1, 0.1), (-0.2, -1.1), (-1, -0.3)]), at("eraser", [(-0.35, 0.35), (0.45, -0.45)])]
        bin_ = [at("clear", [(-0.65, 0.5), (-0.5, -1), (0.5, -1), (0.65, 0.5)]), at("clear", [(-0.9, 0.5), (0.9, 0.5)]), at("clear", [(-0.3, 0.5), (-0.3, 0.8), (0.3, 0.8), (0.3, 0.5)])]
        self.icons.draw(arrow, *pen)
        self.outlines.draw(*eraser, *bin_)

    def draw(self):
        boxes = [self.tool] + ([self.colour] if self.tool == "marker" else [])
        self.chosen.draw(*(rectangle(x - self.HALF, x + self.HALF, y - self.HALF, y + self.HALF) for x, y in (self.places[b] for b in boxes)))
        self.follow(self.mouse)

    def follow(self, point):
        self.mouse = point
        self.rubber.draw(*([circle(point, RUBBER)] if point is not None and self.tool == "eraser" else []))

    def choose(self, tool: str, colour: str | None = None):
        self.tool, self.colour = tool, colour or self.colour
        self.draw()

    def hit(self, point) -> str | None:
        return next((name for name, p in self.places.items() if np.abs(p - point[:2]).max() <= self.HALF + 0.03), None)


PEN = r"(?:marker|pen|pencil|drawing(?: tool| mode)?|annotating|sharpie)"
GONE = r"(?:pointer|mouse|cursor|hand|arrow)"
DRAWN = r"(?:drawings?|ink|scribbles?|writing|doodles?|sketch(?:es)?|annotations?|(?:marker|pen) ?(?:marks?|lines?|strokes?|drawings?)?|marks|markings|board|whiteboard|screen|what i (?:drew|wrote)|everything i (?:drew|wrote|ve drawn))"


def read_tool(request: str) -> tuple[str, str | None] | None:
    """(what to do, a colour): "marker", "eraser", "pointer", "clear" or "colour"."""
    s = re.sub(r"[^a-z' ]", " ", request.lower().replace("i've", "i ve"))
    s = re.sub(r"\beras(?:e|o)rs?\b|\ba racer\b|\brubber\b", "eraser", s)
    s = re.sub(r"\s+", " ", re.sub(r"^\s*(?:(?:please|now|okay|ok|can you|could you|can i|could i|let me|i want to|i want|i'd like|i need|numero) )*|\bplease\b", " ", s)).strip()
    colours = "|".join(INKS)
    get = r"(?:(?:give me|use|get|get me|have|turn on|switch to|change to|pick up|grab|open|start|enable|select|choose|show|show me|bring up|hand me|take) )?(?:(?:the|a|an|my|using|with) )*"
    if re.fullmatch(get + r"eraser(?: tool)?|(?:start |begin )?erasing", s):
        return "eraser", None
    if m := re.fullmatch(rf"{get}(?:({colours}) )?{PEN}(?: (?:in|to) ({colours}))?|(?:start |begin )?(?:to )?(?:draw(?:ing)?|mark(?:ing)?|annotat(?:e|ing)|writ(?:e|ing)|scribbl(?:e|ing))(?: (?:on|over|on top of) (?:it|this|the (?:screen|graph|visual|picture|board)))?(?: in ({colours}))?", s):
        return "marker", next((g for g in m.groups() if g), None)
    if m := re.fullmatch(rf"(?:make|turn|change|set|switch) (?:the )?(?:colou?r of the )?{PEN}(?:'?s? colou?r)? (?:to )?({colours})", s):
        return "marker", m[1]
    if re.fullmatch(rf"(?:put (?:away|down|back)|turn off|stop|stop using|drop|close|hide|disable|no more|done with|finished with|i'm done with) (?:the |with the |my )*(?:{PEN}|eraser|drawing|erasing|writing|marking|annotating)|put (?:the |my )?(?:{PEN}|eraser) (?:away|down|back)|{get}{GONE}|(?:i'm )?(?:done|finished) (?:drawing|erasing|writing|marking)", s):
        return "pointer", None
    if re.fullmatch(rf"(?:erase|clear|wipe|remove|delete|clean|get rid of|rub out)(?: off| away)? (?:all |everything |of |the |my |that |those |these |on )*(?:{DRAWN})(?: (?:off|away|clean))?|erase (?:it all|all of it|everything|all|it)", s):
        return "clear", None
    return None
