"""The parts of the window around the graph: the menu bar, the tabs, and boxes that ask something.

They only draw themselves and say what was clicked. What happens then is in tabs.py.
"""
from __future__ import annotations

import numpy as np

from mathaide import style
from mathaide.ink import TOP
from mathaide.pieces import Fill, Stroke, corners, rectangle, text, text_width
from mathaide.system import SYSTEM

CTRL = "Cmd+" if SYSTEM == "macos" else "Ctrl+"
MENUS = {  # name: (what it's called, its shortcut, the request it makes); None is a line across
    "File": [("New", CTRL + "N", "new file"), ("Open...", CTRL + "O", "open a file"), None, ("Save", CTRL + "S", "save"), ("Save as...", CTRL + "Shift+S", "save as"), None,
             ("New tab", CTRL + "T", "new tab"), ("Close tab", CTRL + "W", "close tab"), ("Reopen closed tab", CTRL + "Shift+T", "reopen tab"), None, ("Quit", CTRL + "Q", "quit")],
    "Edit": [("Undo", CTRL + "Z", "undo"), ("Rename tab...", "", "rename tab"), None, ("Marker", CTRL + "D", "marker"), ("Eraser", CTRL + "E", "eraser"), ("Clear drawings", "", "clear the drawings"), ("Clear highlights and points", "", "clear the marks")],
    "View": [("Zoom in", "", "zoom in"), ("Zoom out", "", "zoom out"), ("Reset view", "", "reset the view"), None, ("Next tab", "Ctrl+Tab", "next tab"), ("Previous tab", "Ctrl+Shift+Tab", "previous tab")],
}
LEFT, WORDS = style.BAR[0] + 0.3, 0.2
GRAPHS = (LEFT + 2.13, LEFT + 3.33, style.BAR[2], style.BAR[3])  # where the list of graphs drops down from


def inside(box, point) -> bool:
    return box[0] <= point[0] <= box[1] and box[2] <= point[1] <= box[3]


def layer(pieces, depth):
    for i, piece in enumerate(pieces):
        piece.set_z_index(TOP + depth + i)
        piece.fix_in_frame()
    return pieces


def clipped(words: str, size: float, room: float) -> str:
    """Words shortened to fit, rather than shrunk until they can't be read."""
    words = words.replace("$", "")
    if text_width(words, size) <= room:
        return words
    while words and text_width(words + "...", size) > room:
        words = words[:-1]
    return words.rstrip() + "..."


class Bar:
    """The menu bar along the top."""

    def __init__(self):
        _, _, bottom, top = style.BAR
        self.open: str | None = None
        self.over = None  # (menu name, row) under the mouse
        self.file = ""
        self.heads = {name: (LEFT + 0.71 * i, LEFT + 0.71 * (i + 1), bottom, top) for i, name in enumerate(MENUS)}
        self.back = Fill(style.PANEL).draw(rectangle(*style.BAR))
        self.lit, self.names, self.saved = Fill(style.AXIS), Fill(style.INK), Fill(style.MUTED)
        self.names.draw(*(text(name, ((a + b) / 2, bottom + 0.1), WORDS, "center") for name, (a, b, *_) in self.heads.items()))
        self.panel, self.edge, self.row, self.words, self.keys, self.rules = Fill(style.PANEL), Stroke(style.AXIS, 1.5), Fill(style.AXIS), Fill(style.INK), Fill(style.MUTED), Stroke(style.AXIS, 1)
        self.mobjects = [*layer([self.back, self.lit, self.names, self.saved], 40), *layer([self.panel, self.edge, self.row, self.rules, self.words, self.keys], 70)]
        self.rows: list = []
        self.box = None

    def draw(self):
        bottom = style.BAR[2]
        self.saved.draw(text(clipped(self.file, WORDS, 6), (style.SIDE[1], bottom + 0.1), WORDS, "right"))
        head = self.open or (self.over and self.over[0])
        self.lit.draw(*([rectangle(*self.heads[head])] if head in self.heads else []))
        self.rows, self.box = [], None
        if not self.open:
            for piece in (self.panel, self.edge, self.row, self.words, self.keys, self.rules):
                piece.draw()
            return
        left = self.heads[self.open][0]
        items = MENUS[self.open]
        wide = 0.75 + max(text_width(i[0], WORDS) + text_width(i[1], WORDS) for i in items if i)
        y, words, keys, rules = bottom - 0.08, [], [], []
        for item in items:
            if item is None:
                rules.append(corners([(left + 0.1, y - 0.06), (left + wide - 0.1, y - 0.06)]))
                y -= 0.12
                continue
            y -= 0.3
            self.rows.append((item[2], (left + 0.05, left + wide - 0.05, y, y + 0.3)))
            words.append(text(item[0], (left + 0.18, y + 0.08), WORDS))
            keys.append(text(item[1], (left + wide - 0.18, y + 0.08), WORDS, "right"))
        self.box = (left, left + wide, y - 0.08, bottom)
        self.panel.draw(rectangle(*self.box))
        self.edge.draw(rectangle(*self.box))
        self.row.draw(*([rectangle(*self.rows[self.over[1]][1])] if self.over and self.over[1] is not None else []))
        self.words.draw(*words)
        self.keys.draw(*keys)
        self.rules.draw(*rules)

    def show(self, name: str | None):
        self.open, self.over = name, None
        self.draw()

    def follow(self, point):
        head = next((name for name, box in self.heads.items() if inside(box, point)), None)
        if self.open and head and head != self.open:
            self.open = head  # sliding along an open bar opens the next menu
        row = next((i for i, (_, box) in enumerate(self.rows) if inside(box, point)), None) if self.open else None
        over = (self.open or head, row) if head or row is not None else None
        if over != self.over or head:
            self.over = over
            self.draw()

    def covers(self, point) -> bool:
        return inside(style.BAR, point) or self.box is not None and inside(self.box, point)

    def press(self, point) -> str | None:
        """The request made by a click here, if it makes one."""
        head = next((name for name, box in self.heads.items() if inside(box, point)), None)
        if head:
            self.show(None if head == self.open else head)
            return None
        return next((request for request, box in self.rows if inside(box, point)), None)


class Strip:
    """The tabs, right above the graph, and the + that adds one."""
    WIDEST, NARROWEST = 2.3, 0.62

    def __init__(self):
        self.back, self.front, self.names, self.dim, self.signs = Fill(style.GRID, 0.6), Fill(style.PANEL), Fill(style.INK), Fill(style.MUTED), Stroke(style.MUTED, 2)
        self.lit = Fill(style.AXIS)
        self.mobjects = layer([self.back, self.front, self.lit, self.names, self.dim, self.signs], 30)
        self.boxes, self.crosses, self.plus, self.shown, self.over = [], [], None, None, None

    def draw(self, titles: list[str], current: int):
        if (titles, current, self.over) == self.shown:
            return
        self.shown = list(titles), current, self.over
        left, right, bottom, top = style.TABS
        size, room = 0.19, right - left - 0.4
        wanted = [min(self.WIDEST, max(1.0, text_width(t.replace("$", ""), size) + 0.6)) for t in titles]
        if sum(wanted) > room:
            wanted = [max(self.NARROWEST, room / len(titles))] * len(titles)
        self.boxes, self.crosses, back, front, names, dim, signs = [], [], [], [], [], [], []
        for i, (title, wide) in enumerate(zip(titles, wanted)):
            box = (left, left + wide - 0.05, bottom, top)
            self.boxes.append(box)
            (front if i == current else back).append(rectangle(box[0], box[1], bottom - (0.03 if i == current else 0), top))
            crossed = len(titles) > 1 and wide > 0.8
            x, y = box[1] - 0.15, (bottom + top) / 2
            self.crosses.append((x - 0.11, x + 0.11, y - 0.11, y + 0.11) if crossed else None)
            if crossed:
                signs += [corners([(x - 0.05, y - 0.05), (x + 0.05, y + 0.05)]), corners([(x - 0.05, y + 0.05), (x + 0.05, y - 0.05)])]
            (names if i == current else dim).append(text(clipped(title, size, box[1] - box[0] - (0.42 if crossed else 0.2)), (box[0] + 0.12, y - 0.065), size))
            left += wide
        self.plus = (left, left + 0.3, bottom, top)
        x, y = left + 0.15, (bottom + top) / 2
        signs += [corners([(x - 0.08, y), (x + 0.08, y)]), corners([(x, y - 0.08), (x, y + 0.08)])]
        lit = {"+": self.plus}.get(self.over, self.crosses[self.over[1]] if isinstance(self.over, tuple) and self.over[1] < len(self.crosses) else None)
        for piece, drawn in ((self.back, back), (self.front, front), (self.names, names), (self.dim, dim), (self.signs, signs), (self.lit, [rectangle(*lit)] if lit else [])):
            piece.draw(*drawn)

    def hit(self, point):
        """ "+", ("close", i), ("tab", i) or None."""
        if self.plus and inside(self.plus, point):
            return "+"
        for i, (box, cross) in enumerate(zip(self.boxes, self.crosses)):
            if cross and inside(cross, point):
                return "close", i
            if inside(box, point):
                return "tab", i
        return None

    def follow(self, point):
        over = self.hit(point)
        self.over = over if over == "+" or over and over[0] == "close" else None


class Box:
    """Something in the middle of the window that has to be answered: a name, a file or a choice."""
    ROWS = 9

    def __init__(self):
        self.shade, self.panel, self.edge = Fill(style.BACKGROUND, 0.7).draw(rectangle(-7.2, 7.2, -4.1, 4.1)), Fill(style.PANEL), Stroke(style.AXIS, 1.5)
        self.field, self.lit, self.title, self.words, self.dim, self.caret, self.bad = Fill(style.BACKGROUND), Fill(style.AXIS), Fill(style.ACCENT), Fill(style.INK), Fill(style.MUTED), Stroke(style.ACCENT, 3), Fill(style.HANDLE)
        self.mobjects = layer([self.shade, self.panel, self.edge, self.field, self.lit, self.title, self.words, self.dim, self.caret, self.bad], 85)
        self.open = False

    def ask(self, heading: str, buttons: list[tuple[str, object]], note: str = "", typed: str | None = None, rows: list[tuple[str, str, object]] = ()):
        """Buttons and rows each come with what to call when they're picked; what's typed is passed to the first button."""
        self.heading, self.buttons, self.note, self.typed, self.rows = heading, buttons, note, typed, list(rows)
        self.open, self.over, self.first, self.problem = True, None, 0, ""
        self.fresh = bool(typed)  # typing replaces the suggestion
        self.draw()

    def close(self):
        self.open = False

    def scroll(self, by: int):
        self.first = int(np.clip(self.first + by, 0, max(0, len(self.rows) - self.ROWS)))
        self.draw()

    def draw(self):
        half, shown = 2.9, self.rows[self.first:self.first + self.ROWS]
        tall = 1.45 + (0.65 if self.typed is not None else 0) + (0.34 * len(shown) + 0.1 if shown else 0) + (0.3 if self.note else 0) + (0.3 if self.problem else 0)
        left, right, bottom, y = -half, half, -tall / 2, tall / 2
        self.box, self.places = (left, right, bottom, y), []
        words, dim, lit = [], [], []
        y -= 0.42
        self.title.draw(text(self.heading, (left + 0.3, y), 0.27, max_width=2 * half - 0.6))
        if self.note:
            y -= 0.33
            dim.append(text(self.note, (left + 0.3, y), 0.2, max_width=2 * half - 0.6))
        if self.typed is not None:
            y -= 0.6
            self.field.draw(rectangle(left + 0.3, right - 0.3, y - 0.05, y + 0.35))
            line = self.typed.replace("$", "")
            wide = min(text_width(line, 0.25), 2 * half - 0.9)
            (dim if self.fresh else words).append(text(line, (left + 0.42, y + 0.08), 0.25, max_width=2 * half - 0.9))
            self.caret.draw(corners([(left + 0.46 + wide, y + 0.02), (left + 0.46 + wide, y + 0.29)]))
        else:
            self.field.draw()
            self.caret.draw()
        y -= 0.12
        for i, (name, extra, run) in enumerate(shown):
            y -= 0.34
            box = (left + 0.2, right - 0.2, y - 0.04, y + 0.28)
            self.places.append((box, run))
            words.append(text(clipped(name, 0.22, 3.6), (left + 0.35, y + 0.06), 0.22))
            dim.append(text(extra, (right - 0.35, y + 0.06), 0.19, "right"))
        if len(self.rows) > self.ROWS:
            dim.append(text(f"{self.first + 1} to {self.first + len(shown)} of {len(self.rows)}: scroll for more", (left + 0.3, bottom + 0.28), 0.18))
        self.bad.draw(text(self.problem, (left + 0.3, bottom + 0.75), 0.2, max_width=2 * half - 0.6) if self.problem else np.zeros((0, 3)))
        at = right - 0.3
        for name, run in self.buttons[::-1]:
            wide = text_width(name, 0.22) + 0.4
            box = (at - wide, at, bottom + 0.2, bottom + 0.55)
            self.places.append((box, run))
            words.append(text(name, (at - wide / 2, bottom + 0.3), 0.22, "center"))
            lit.append(rectangle(*box))
            at -= wide + 0.15
        if self.over is not None and self.over < len(self.places):
            lit.append(rectangle(*self.places[self.over][0]))
        self.panel.draw(rectangle(*self.box))
        self.edge.draw(rectangle(*self.box), *lit[:len(self.buttons)])
        self.lit.draw(*lit[len(self.buttons):])
        self.words.draw(*words)
        self.dim.draw(*dim)

    def follow(self, point):
        over = next((i for i, (box, _) in enumerate(self.places) if inside(box, point)), None)
        if over != self.over:
            self.over = over
            self.draw()

    def press(self, point):
        """What to call for a click here, or None."""
        return next((run for box, run in self.places if inside(box, point)), None)

    def type(self, typed: str):
        if self.typed is not None and typed.isprintable() and len(self.typed) < 60:
            self.typed, self.fresh, self.problem = ("" if self.fresh else self.typed) + typed, False, ""
            self.draw()

    def rub(self, everything=False):
        if self.typed is not None:
            self.typed, self.fresh = "" if everything or self.fresh else self.typed[:-1], False
            self.draw()

    def complain(self, problem: str):
        self.problem = problem
        self.draw()
