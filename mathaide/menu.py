"""The list of everything to ask for, dropped down from the top left of the window.

Each entry is itself a request, so the list also shows what to say. To add one,
put it under its heading with a more particular example.
"""
from __future__ import annotations

import re

import numpy as np

from mathaide import style
from mathaide.ink import TOP
from mathaide.panels import GRAPHS as BUTTON
from mathaide.pieces import Fill, Stroke, corners, rectangle, text

COLUMNS = [
    [("Functions", [("Graph of a function", "plot e^(-x^2)"), ("Several functions", "plot sin x and cos x"), ("Piecewise function", "x^2 if x < 0, x + 1 otherwise"),
                    ("Parametric curve", "x = cos 3t, y = sin 2t"), ("Polar graph", "rose with 8 petals"), ("Implicit curve", "x^2 + y^2 = 9")]),
     ("Calculus", [("Limit", "limit of sin(x)/x as x approaches 0"), ("Tangent line", "tangent line of x^2 at 1"), ("Riemann sum", "riemann sum of x^2 from 0 to 3"),
                   ("Taylor series", "taylor series of ln x at 2"), ("Fourier series", "fourier series of a square wave"), ("Slope field", "slope field dy/dx = x - y")])],
    [("In three dimensions", [("3D surface", "z = x^2 - y^2"), ("Contour map", "contour map of sin x + cos y"), ("Helix", "trefoil knot"), ("Vector field", "vector field (-y, x)"),
                              ("3D vector field", "3d vector field"), ("Klein bottle", "mobius strip")]),
     ("Vectors and matrices", [("2D vectors", "vectors (3,1) and (1,2)"), ("3D vectors", "vectors (1,2,3) and (2,0,1)"), ("Cross product", "dot product of (4,1) and (2,3)"),
                               ("2x2 matrix", "inverse of [[1,2],[3,4]]"), ("3x3 matrix", "rotate 90 degrees about the x axis"), ("Eigenvectors", "eigenvectors of [[2,1],[1,2]]")])],
    [("Numbers, sets and shapes", [("Number line", "x < -1 or x >= 3"), ("Complex number", "5th roots of unity"), ("Complex function", "f(z) = z^2"), ("Venn diagram", "venn diagram of cats, dogs and birds"),
                                   ("Triangle", "3-4-5 triangle"), ("Flat shape", "circle with radius 5"), ("3D shape", "sphere of radius 3"), ("Circle inside a square", "a cone inside a cylinder")]),
     ("Fractals", [("Mandelbrot set", "mandelbrot set"), ("Julia set", "julia set with c = -0.4 + 0.6i"), ("Newton's fractal", "newton's fractal of z^4 - 1")])],
    [("Statistics", [("Bar graph", "bar graph of apples 5, oranges 3 and bananas 7"), ("Line graph", "line graph of 3, 5, 8, 2"), ("Pie chart", "pie chart of 3, 5 and 10"), ("Histogram", "histogram with 12 bins"),
                     ("Box plot", "box plot of 1 2 3 4 20"), ("Scatter plot", "strong negative correlation"), ("Mean and median", "mean of 3, 5 and 10"), ("Standard deviation", "standard deviation between x^n points"),
                     ("Normal distribution", "the 68 95 99.7 rule"), ("Binomial distribution", "at least 7 heads in 10 flips"), ("Central limit theorem", "roll two dice"),
                     ("Confidence interval", "95% confidence interval"), ("Hypothesis test", "hypothesis test with z = 2.1"), ("Bayes' theorem", "bayes theorem")])],
    [("Picking and arranging", [("Permutations", "arrange 3 of 5 books"), ("Combinations", "52 choose 5"), ("Factorial", "5 factorial"), ("Subsets", "subsets of 5 things"), ("Letters of a word", "arrange the letters in mississippi"), ("Round a table", "necklaces with 6 beads"),
                   ("Derangements", "derangements of 5 hats"), ("Counting tree", "tree diagram of 3 shirts, 2 trousers and 4 hats"), ("Pascal's triangle", "pascal's triangle with 32 rows, only odd"), ("Binomial theorem", "expand (x + y)^5"),
                   ("Splitting into groups", "split 5 people into 2 groups"), ("Number partitions", "partitions of 8 into odd parts"), ("Making change", "change for 50 cents")])],
    [("Counting problems", [("Stars and bars", "share 7 identical sweets among 3 children"), ("Paths on a grid", "paths on a 6 by 4 grid"), ("Catalan numbers", "triangulations of a hexagon"), ("Squares and dominoes", "ways to climb 6 stairs"), ("Inclusion and exclusion", "divisible by 2, 3 or 5 up to 100"), ("Pigeonhole principle", "13 pigeons in 12 holes"), ("Handshakes", "handshakes between 10 people"),
                   ("Birthday problem", "birthday problem with 30 people"), ("Poker hands", "how many flushes are there in poker"), ("Queens puzzle", "8 queens"), ("Tower of Hanoi", "tower of hanoi with 5 disks")]),
     ("Machine learning", [("Perceptron", "perceptron learning the or gate"), ("Multi-layer perceptron", "neural network with 3 hidden layers of 5 neurons on moons"), ("Recurrent network", "rnn that spells banana"), ("LSTM network", "lstm that spells numero"), ("Hopfield network", "hopfield network storing x, o and t"),
                   ("Gradient descent", "gradient descent on x^2/8 + y^2"), ("Convolution", "convolution with a blur filter"), ("k-means clustering", "k-means with 4 clusters"), ("Activation function", "relu")])],
]
WIDTH, ROW, PAD = 2.27, 0.285, 0.2

THING = r"(?:(?:menu|list|options|choices|dropdown|drop down|catalogue|catalog|index)(?: of (?:everything|graphs|visuals|options|things)(?: (?:i|you|we) can (?:ask(?: for)?|graph|draw|show|do))?)?)"
OPEN = rf"(?:(?:show|open|give|bring up|pull up|display|drop down)(?: me| us)? )?(?:the |a |your )?{THING}|(?:help|(?:show me |tell me |list )?(?:what|everything|all) (?:else )?(?:can )?(?:you|i|we)(?: can)? (?:do|show|ask|graph|draw|plot|make)(?: me| for| you)*(?: to (?:graph|draw|show|plot))?)"
CLOSE = rf"(?:close|hide|shut|dismiss|put away|get rid of) (?:the |that |this )?{THING}"


def read_menu(request: str) -> bool | None:
    """True to open the list, False to close it, None if it's about something else."""
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z' ]|\b(?:please|numero)\b", " ", request.lower())).strip()
    return True if re.fullmatch(OPEN, s) else False if re.fullmatch(CLOSE, s) else None


class Menu:
    """A button, and the panel of requests under it."""

    def __init__(self):
        self.open, self.over = False, None
        left, right, bottom, top = BUTTON
        self.button = [Fill(style.AXIS), Stroke(style.INK, 2.5), Fill(style.INK).draw(text("Graphs", (left + 0.4, bottom + 0.1), 0.2))]
        left = style.PLOT[0]
        self.places: dict[str, tuple] = {}
        self.examples: dict[str, str] = {}
        lines, names, x, lowest = [], [], left + PAD, bottom
        for column in COLUMNS:
            y = bottom - 0.12 - PAD
            for heading, entries in column:
                y -= ROW
                lines.append(text(heading, (x, y + 0.07), 0.2, max_width=WIDTH - 0.2))
                for name, example in entries:
                    y -= ROW
                    self.places[name], self.examples[name] = (x - 0.1, x + WIDTH - 0.2, y - 0.03, y + ROW - 0.03), example
                    names.append(text(name, (x, y + 0.06), 0.21, max_width=WIDTH - 0.35))
                y -= 0.17
            x, lowest = x + WIDTH, min(lowest, y)
        self.box = (left, x - 0.1, lowest - 0.42, bottom - 0.12)
        self.panel = [Fill(style.PANEL).draw(rectangle(*self.box)), Stroke(style.AXIS, 1.5).draw(rectangle(*self.box)), Fill(style.AXIS), Fill(style.ACCENT).draw(*lines), Fill(style.INK).draw(*names), Fill(style.MUTED)]
        for i, piece in enumerate([*self.button, *self.panel]):
            piece.set_z_index(TOP + 60 + i)
            piece.fix_in_frame()
        self.draw()

    @property
    def mobjects(self):
        return [*self.button, *(self.panel if self.open else [])]

    def draw(self):
        left, right, bottom, top = BUTTON
        y = (bottom + top) / 2
        self.button[0].draw(*([rectangle(*BUTTON)] if self.open else []))
        self.button[1].draw(*(corners([(left + 0.12, y + k * 0.065), (left + 0.29, y + k * 0.065)]) for k in (-1, 0, 1)))
        self.panel[2].draw(*([rectangle(*self.places[self.over])] if self.over else []))
        said = f"for example:  {self.examples[self.over]}" if self.over else "click one, or say its name"
        self.panel[5].draw(text(said, (self.box[0] + PAD, self.box[2] + 0.2), 0.2, max_width=self.box[1] - self.box[0] - 2 * PAD))

    def show(self, wanted: bool):
        self.open, self.over = wanted, None
        self.draw()

    @staticmethod
    def inside(box, point) -> bool:
        return box[0] <= point[0] <= box[1] and box[2] <= point[1] <= box[3]

    def follow(self, point):
        """Light up the entry under the mouse."""
        over = next((name for name, box in self.places.items() if self.inside(box, point)), None)
        if over != self.over:
            self.over = over
            self.draw()

    def covers(self, point) -> bool:
        return self.inside(BUTTON, point) or self.open and self.inside(self.box, point)
