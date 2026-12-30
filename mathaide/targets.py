"""What can be highlighted in each visual, and the words for it.

A target borrows the outline of something already drawn, so a highlight always
follows it. Its words are matched against the whole phrase after "the".
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial import ConvexHull

from mathaide.groups import Group, member_words
from mathaide.pieces import circle, corners
from mathaide.request import RequestError
from mathaide.visuals.shapes import Shapes, SolidShapes

ORDER = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
NTH = rf"(?:{'|'.join(ORDER)}|\d+(?:st|nd|rd|th)|last|left-?most|right-?most)"
MOST, LEAST = r"(?:tallest|highest|biggest|largest|longest|greatest|top)", r"(?:shortest|lowest|smallest|least)"


@dataclass
class Target:
    name: str                     # as it's called in messages
    words: str
    paths: Callable[[], list]     # screen outlines, right now
    filled: bool = False          # coloured in, rather than traced
    above: object = None          # the piece it's drawn just over


def outlines(*pieces) -> list[np.ndarray]:
    """The separate outlines of what's drawn, from left to right."""
    out = []
    for piece in pieces:
        points, start = piece.get_points(), 0
        if len(points) < 3:
            continue
        for end in piece.get_subpath_end_indices():
            if end - start >= 2:
                out.append(np.array(points[start:end + 1]))
            start = end + 2
    return sorted(out, key=lambda p: p[:, 0].min())


def which(word: str, items: list, size: Callable) -> int | None:
    """The index that "third", "last" or "tallest" picks out."""
    if not items:
        return None
    if re.fullmatch(MOST, word):
        return int(np.argmax([size(i) for i in items]))
    if re.fullmatch(LEAST, word):
        return int(np.argmin([size(i) for i in items]))
    if word in ("last", "rightmost", "right-most"):
        return len(items) - 1
    i = 0 if word.startswith("left") else ORDER.get(word, int(re.match(r"\d+", word)[0]) - 1 if word[0].isdigit() else 0)
    return i if i < len(items) else None


def piece(name, words, *drawn, filled=False) -> Target:
    return Target(name, words, lambda: outlines(*drawn), filled, drawn[-1])


def dots(spots, radius=0.11) -> list[np.ndarray]:
    return [circle(p, radius) for p in spots]


def trace(points) -> list[np.ndarray]:
    return [corners(points)]


# ---- Shapes -----------------------------------------------------------------

WHOLE = r"(?:outline|edges?|border|boundary|boundaries|rim|perimeter|circumference|distance around)"
INSIDE = r"(?:inside|interior|area|fill|filling|region|disk|disc|surface|space inside)"


def flat_member(visual, i) -> list[Target]:
    """The parts of one flat shape."""
    def now():
        return visual.shape.each(visual.sizes(now=True))[i]

    shape = now()[0]
    rim, body = visual.rims[i], visual.bodies[i]
    last = visual.rims[-1]

    def place(find):
        """Screen points for something in the shape's own coordinates."""
        def run():
            _, d, at = now()
            return [visual.place(np.asarray(line, float) + at) for line in find(d)]
        return run

    def lines(find):
        return lambda: [corners(p) for p in place(find)()]

    round_shape = shape.name in ("circle", "ellipse")
    out = [Target("circumference" if round_shape else "perimeter", WHOLE + ("" if round_shape else r"|(?:all )?(?:\d )?sides"), lambda: outlines(rim), above=last),
           Target("area", INSIDE, lambda: outlines(body), True, body),
           Target("centre", r"(?:cent(?:er|re)|middle)(?: point)?", lambda: dots(p[0] for p in place(lambda d: [[visual_middle(shape, d)]])()), True, last)]
    helpers = shape.helpers(now()[1])
    if shape.name == "circle":
        out += [Target("radius", r"radius|radii|r", lines(lambda d: shape.helpers(d)[:1]), above=last),
                Target("diameter", r"diameter|width", lines(lambda d: [[(-d["radius"], 0), (d["radius"], 0)]]), above=last)]
        return out
    if shape.name == "ellipse":
        return out + [Target("half-width", r"half-?width|a|horizontal radius|semi-?major(?: axis)?", lines(lambda d: shape.helpers(d)[:1]), above=last),
                      Target("half-height", r"half-?height|b|vertical radius|semi-?minor(?: axis)?", lines(lambda d: shape.helpers(d)[1:]), above=last)]

    def sides():
        pts = visual.place(shape.outline(now()[1]) + now()[2])
        return [np.array(pair) for pair in zip(pts, np.roll(pts, -1, axis=0))]

    def length(side):
        return np.hypot(*(side[1] - side[0]))

    def side(choose):
        def run():
            every = sides()
            return [corners(every[k]) for k in np.atleast_1d(choose(every))]
        return run

    def furthest(axis, sign):
        return lambda every: int(np.argmax([sign * s[:, axis].mean() for s in every]))

    out += [Target(f"{word} side", rf"{word}(?:[- ]?hand)?(?: (?:side|edge))" + ("|base|width|bottom" if word == "bottom" else "|top" if word == "top" else ""), side(furthest(axis, sign)), above=last)
            for word, axis, sign in (("bottom", 1, -1), ("top", 1, 1), ("left", 0, -1), ("right", 0, 1))]
    out += [Target("longest side", r"hypotenuse|length|(?:longest|biggest) (?:side|edge)", side(lambda every: int(np.argmax([length(s) for s in every]))), above=last),
            Target("shortest side", r"(?:shortest|smallest) (?:side|edge)", side(lambda every: int(np.argmin([length(s) for s in every]))), above=last),
            Target("corners", r"(?:all )?(?:the )?(?:\d )?(?:corners?|vertices|vertexes|vertex|points)", lambda: dots(s[0] for s in sides()), True, last)]
    n = len(shape.outline(now()[1]))
    out += [Target(f"side {k + 1}", rf"(?:{list(ORDER)[k]}|{k + 1}(?:st|nd|rd|th)) (?:side|edge)|(?:side|edge) {k + 1}", side(lambda _, k=k: k), above=last) for k in range(min(n, len(ORDER)))]

    def corners_with_neighbours():
        spots = [s[0] for s in sides()]
        return [(p, spots[(k + 1) % len(spots)], spots[k - 1]) for k, p in enumerate(spots)]

    def arcs(picked=lambda *_: True):
        return lambda: [visual._angle(*three) for k, three in enumerate(corners_with_neighbours()) if picked(k, *three)]

    def square_on(_, p, q, r):
        a, b = np.asarray(q) - p, np.asarray(r) - p
        return abs(np.dot(a, b)) < 1e-3 * np.linalg.norm(a) * np.linalg.norm(b)

    out += [Target("angles", r"(?:all )?(?:the )?(?:\d )?angles?", arcs(), above=last),
            Target("right angle", r"(?:all )?(?:the )?(?:\d )?right angles?", arcs(square_on), above=last)]
    if shape.name == "triangle":
        out += [Target(f"side {name}", rf"side {name}|{name}", side(lambda _, k=k: k), above=last) for name, k in (("a", 1), ("b", 2), ("c", 0))]
        out += [Target(f"angle {name.upper()}", rf"angle {name}", arcs(lambda i, *_, k=k: i == k), above=last) for k, name in enumerate("abc")]
        out += [Target(f"corner {name.upper()}", rf"(?:corner|vertex|point) {name}" + ("|top corner|top point|apex|tip" if name == "c" else ""), lambda k=k: dots([sides()[k][0]]), True, last) for k, name in enumerate("abc")]
        out.append(Target("legs", r"(?:\d )?(?:legs|short(?:er)? sides)", side(lambda every: np.argsort([length(s) for s in every])[:2]), above=last))
        helpers = helpers[:1]
    if shape.name in ("rectangle", "square", "parallelogram", "trapezoid", "rhombus"):
        out.append(Target("diagonal", r"diagonal", lines(lambda d: [shape.outline(d)[[0, 2]]]), above=last))
        out.append(Target("diagonals", r"(?:both |\d )?diagonals", lines(lambda d: [shape.outline(d)[[0, 2]], shape.outline(d)[[1, 3]]]), above=last))
    if shape.name in ("triangle", "parallelogram", "trapezoid") and helpers:
        out.append(Target("height", r"height|altitude|h", lines(lambda d: shape.helpers(d)[:1]), above=last))
    elif shape.name in ("rectangle", "square"):
        out.append(Target("height", r"height|h", side(furthest(0, 1)), above=last))
    if shape.name == "polygon":
        out.append(Target("apothem", r"apothem|radius|line inside", lines(lambda d: shape.helpers(d)), above=last))
    return out


def visual_middle(shape, d):
    if shape.name == "triangle":
        return shape.outline(d).mean(axis=0)
    low, high = shape.bounds(d)
    return (low + high) / 2


def solid_member(visual, i) -> list[Target]:
    """The parts of one solid, traced where they appear on the screen."""
    def now():
        return visual.shape.each(visual.sizes(now=True))[i]

    shape, last = now()[0], visual.lines
    sharp = shape.name in ("box", "cube", "prism", "pyramid", "tetrahedron")
    pointed = shape.name in ("cone", "pyramid", "tetrahedron")

    def lines(find, dotted=False):
        def run():
            _, d, at = now()
            placed = [visual.place(np.asarray(line, float) + at) for line in find(d)]
            return [corners(p) for p in placed]
        return run

    def face(find):
        def run():
            return [corners(np.vstack([p, p[:1]])) for p in (visual.place(np.asarray(line, float) + now()[2]) for line in find(now()[1]))]
        return run

    def everything(d):
        points = np.vstack(shape.edges(d))
        return np.vstack([points, [(0, 0, shape.tall(d))]]) if pointed else points

    def hull():
        _, d, at = now()
        p = visual.place(everything(d) + at)
        edge = p[ConvexHull(p).vertices]
        return [corners(np.vstack([edge, edge[:1]]))]

    def level(high):
        """The flat face at the top or the bottom."""
        def find(d):
            tall = shape.tall(d)
            flat = [e for e in shape.edges(d) if len(e) > 2 and np.ptp(e[:, 2]) < 1e-6 and abs(e[0, 2] - (tall if high else 0)) < 1e-6]
            return flat[:1]
        return find

    def spots(d):
        points = np.round(everything(d), 6)
        return np.unique(points, axis=0)

    out = [Target("edges", r"(?:all )?(?:the )?(?:\d+ )?(?:edges?|outline|border|rims?|sides)", lines(lambda d: shape.edges(d)), above=last)]
    if shape.name == "torus":
        out.append(Target("surface", INSIDE + r"|volume", lines(lambda d: shape.edges(d)), above=last))
    else:
        out.append(Target("surface", INSIDE + r"|volume|(?:curved|lateral|whole|entire) (?:surface|side|area|face)|faces", hull, True, last))
    if shape.name not in ("sphere", "torus"):
        out.append(Target("base", r"(?:base|bottom|floor)(?: face| circle| area)?|bottom", face(level(False)), True, last))
        if not pointed:
            out.append(Target("top", r"(?:top|lid)(?: face| circle| area)?", face(level(True)), True, last))
    if pointed:
        out.append(Target("tip", r"apex|tip|top|peak|point|top (?:point|corner|vertex)", lambda: dots(visual.place([np.array([0, 0, shape.tall(now()[1])]) + now()[2]])), True, last))
    if sharp:
        out.append(Target("corners", r"(?:all )?(?:the )?(?:\d+ )?(?:corners?|vertices|vertexes)", lambda: dots(visual.place(spots(now()[1]) + now()[2]), 0.09), True, last))
        out.append(Target("base edges", r"perimeter|circumference|(?:base|bottom) (?:edges?|perimeter|outline)", face(level(False)), above=last))
    else:
        out.append(Target("circumference", r"circumference|perimeter|equator|circle|(?:base|bottom) (?:edge|circumference|circle|rim)",
                          lines(lambda d: shape.edges(d)[:1]), above=last))
    labels = {}
    for line in shape.helpers(now()[1]):
        upright = abs(line[1][2] - line[0][2]) > 1e-9
        labels.setdefault("height" if upright else "radius", len(labels))
    for name, k in labels.items():
        out.append(Target(name, {"height": r"height|altitude|h", "radius": r"radius|r"}[name], lines(lambda d, k=k: shape.helpers(d)[k:k + 1]), above=last))
    if "height" not in labels and sharp:
        def upright(d):
            """The upright edge that carries the h."""
            pairs = [pair for e in shape.edges(d) for pair in zip(e, e[1:]) if abs(pair[0][2] - pair[1][2]) > 1e-6]
            return [np.array(max(pairs, key=lambda p: p[0][0] - p[0][1]))]
        out.append(Target("height", r"height|altitude|h", lines(upright), above=last))
    if "radius" in labels:
        out.append(Target("diameter", r"diameter", lines(lambda d: [[2 * np.asarray(shape.helpers(d)[labels["radius"]][0], float) - shape.helpers(d)[labels["radius"]][1], shape.helpers(d)[labels["radius"]][1]]]), above=last))
    if shape.name == "cone":
        out.append(Target("slant", r"slant(?: height)?|s", lines(lambda d: [[(d["radius"], 0, 0), (0, 0, d["height"])]]), above=last))
    return out


def shape_targets(visual) -> list[Target]:
    parts = solid_member if isinstance(visual, SolidShapes) else flat_member
    if not isinstance(visual.shape, Group):
        own = parts(visual, 0)
        whole = "surface" if isinstance(visual, SolidShapes) else "area"
        inside = next(t for t in own if t.name == whole)
        names = r"(?:whole |entire )?(?:shape|figure|solid|" + "|".join(re.sub(r"\?P<\w+>", "?:", p) for p in shape_names(visual.shape)) + ")"
        return [*own, Target(visual.shape.name, names, inside.paths, inside.filled, inside.above)]
    out, seen = [], {}
    for i, (name, words) in enumerate(zip(visual.shape.names, member_words(visual.shape))):
        words = words.replace(r"\b", "")
        own = parts(visual, i)
        for t in own:
            out.append(Target(f"{name}'s {t.name}", rf"(?:{words})(?:'s?)? (?:{t.words})|(?:{t.words}) (?:of|on|in|around) (?:the )?(?:{words})", t.paths, t.filled, t.above))
            seen.setdefault((t.name, t.words), []).append((name, t))
        inside = own[1]
        out.append(Target(f"{name}", words, inside.paths, inside.filled, inside.above))
    for (name, words), owners in seen.items():
        if len(owners) == 1:
            t = owners[0][1]
            out.append(Target(f"{owners[0][0]}'s {name}", words, t.paths, t.filled, t.above))
        else:
            def ask(owners=owners, name=name):
                raise RequestError(f"Whose {name}? Say, for example, the {owners[0][0]}'s {name}.")
            out.append(Target("", words, ask))
    both = [t for t in out if t.name in visual.shape.names]
    out.append(Target("shapes", r"(?:both|all|everything|them|shapes|both shapes|all the shapes)", lambda: [p for t in both for p in t.paths()], True, both[0].above))
    return out


def shape_names(shape) -> list[str]:
    from mathaide.groups import plain_names
    return [pattern.replace(r"\b", "") for _, pattern in plain_names(shape)]


# ---- Everything else --------------------------------------------------------

# For each visual: (name, words, pieces, whether it's coloured in).
TABLE = {
    "taylor": [("polynomial", r"(?:taylor |maclaurin )?(?:polynomial|approximation|series)|(?:the )?yellow (?:curve|line)", "poly", 0),
               ("error", r"error|gap|difference", "gap", 1), ("interval of convergence", r"(?:band|interval|region|radius)(?: of convergence)?", "band", 1),
               ("centre", r"cent(?:er|re)(?: point)?|expansion point|red (?:dot|point)", "handle.dot", 1)],
    "tangent": [("tangent line", r"tangent(?: line)?|secant(?: line)?|line|slope|derivative|yellow line", "line", 0), ("rise and run", r"rise|run|rise (?:and|over) run|triangle|steps?", "rise", 0),
                ("point", r"(?:red )?(?:point|dot)(?: of tangency)?|point a", "handle.dot", 1)],
    "riemann": [("rectangles", r"(?:all )?(?:the )?(?:rectangles|bars|strips|boxes|slices|area|estimate|approximation)", "above below", 1)],
    "fourier": [("sum", r"sum|series|approximation|fourier series|yellow (?:curve|line)", "sum", 0), ("circles", r"circles?|rings?", "rings", 0), ("arms", r"arms?|radii|spokes", "arms", 0),
                ("pen", r"pen|tip|(?:red )?(?:dot|point)", "pen", 1)],
    "limit": [("limit", r"limit(?: line| value)?|target", "target", 0), ("epsilon band", r"epsilon(?: band| strip)?|horizontal band", "good_y", 1),
              ("delta band", r"delta(?: band| strip)?|vertical band", "good_x", 1), ("hole", r"hole|gap", "hole_rim", 0), ("moving points", r"(?:moving |red )?(?:dots|points)", "walkers", 1)],
    "vector": [("vector u", r"(?:first |blue )(?:vector|arrow)|(?:vector |arrow )?u|vector|arrow", "arrows.0", 1), ("vector v", r"(?:second |yellow )(?:vector|arrow)|(?:vector |arrow )?v", "arrows.1", 1), ("vector w", r"(?:third |purple )(?:vector|arrow)|(?:vector |arrow )?w", "arrows.2", 1), ("vector p", r"(?:fourth |pink )(?:vector|arrow)|(?:vector |arrow )?p", "arrows.3", 1),
               ("result", r"(?:green )?(?:sum|result(?:ant)?|projection|cross product|product|total|answer)(?: vector| arrow)?|green (?:vector|arrow)", "result", 1),
               ("area", r"area|parallelogram|(?:shaded )?region", "shape", 1), ("dashed lines", r"helpers?|components?|helper lines", "helpers", 0)],
    "matrix": [("i-hat", r"i[ -]?hat|(?:first |blue )(?:column|vector|arrow|basis vector)", "i_arrow", 1), ("j-hat", r"j[ -]?hat|(?:second |yellow )(?:column|vector|arrow|basis vector)", "j_arrow", 1),
               ("k-hat", r"k[ -]?hat|(?:third |purple )(?:column|vector|arrow|basis vector)", "k_arrow", 1),
               ("v", r"(?:vector |original vector )?v|original vector|input(?: vector)?|vector", "before", 1), ("Av", r"a ?v|result(?:ing vector)?|output(?: vector)?|transformed vector|green (?:vector|arrow)", "after", 1),
               ("area", r"area|determinant|parallelogram|unit square|square|yellow area", "area", 1), ("eigenvectors", r"eigenvectors?|eigen ?lines?", "eigen_lines", 0),
               ("grid", r"(?:moved |blue |transformed )?grid(?: ?lines)?", "grid", 0)],
    "bars": [("bars", r"(?:all )?(?:the )?bars", "rising falling", 1), ("mean line", r"(?:mean|average)(?: line)?|line at the mean", "line", 0)],
    "line": [("line", r"line|path|graph|curve", "path", 0), ("points", r"points|dots", "tops.dots", 1), ("mean line", r"(?:mean|average)(?: line)?", "line", 0)],
    "histogram": [("bars", r"(?:all )?(?:the )?bars", "bars", 1), ("curve", r"(?:normal |bell )?curve", "curve", 0), ("mean", r"(?:mean|average)(?: line)?", "mean_line", 0), ("median", r"median(?: line)?", "median_line", 0)],
    "dots": [("dots", r"(?:all )?(?:the )?(?:dots|points|data)", "beads", 1), ("mean", r"(?:mean|average)(?: triangle| point)?|balance point|pivot", "pivot", 1), ("median", r"median(?: line)?", "centre", 0), ("mode", r"mode|most common(?: value)?", "common", 1)],
    "box": [("box", r"box|middle half|interquartile range|iqr", "body", 1), ("whiskers", r"whiskers?|outline", "frame_line", 0), ("median", r"median(?: line)?|middle(?: line)?", "middle", 0), ("outliers", r"outliers?", "odd", 1)],
    "spread": [("band", r"(?:green )?(?:band|region|area)|standard deviation|one standard deviation", "band", 1), ("curve", r"curve|function|graph", "curve", 0), ("distances", r"distances?|gaps?|deviations?|lines to the mean", "gaps", 0),
               ("mean", r"(?:mean|average)(?: line)?", "mean_line", 0), ("squares", r"squares?|squared distances", "boxes", 1), ("points", r"(?:all )?(?:the )?(?:points|dots|data)", "dots.dots", 1)],
    "scatter": [("line", r"(?:best fit |regression )?line(?: of best fit)?|best fit|fit|regression|trend(?: ?line)?", "line", 0), ("points", r"(?:all )?(?:the )?(?:points|dots|data)", "dots.dots", 1),
                ("residuals", r"residuals?|gaps?|errors?|distances", "gaps", 0), ("squares", r"squares?|squared (?:residuals|errors)", "boxes", 1), ("centre", r"mean(?: point)?|cent(?:er|re)|average", "centre", 1)],
    "distribution": [("curve", r"(?:bell |blue |normal )?(?:curve|bell|distribution|line|bars)", "curve", 0), ("shaded part", r"shaded (?:part|area|region)|probability|area|shading|tails?", "shaded", 1),
                     ("other curve", r"(?:other|purple|normal|second) (?:curve|distribution)", "other", 0), ("standard deviations", r"standard deviations?|spans?|sigmas?|spread", "spans", 0)],
    "test": [("curve", r"(?:bell |blue |null )?(?:curve|distribution|hypothesis)", "curve", 0), ("other curve", r"(?:other|purple|alternative) (?:curve|distribution|hypothesis)", "other", 0),
             ("rejection region", r"(?:rejection|critical|red) (?:region|area)|alpha|tails?", "reject", 1), ("p value", r"p[ -]?value|yellow (?:area|region)", "p_area", 1), ("test statistic", r"test statistic|statistic|z|line|yellow line", "line", 0)],
    "bayes": [("whole square", r"square|everything", "pieces.0 pieces.1 pieces.2 pieces.3", 1), ("true positives", r"true positives?|ill and positive", "pieces.0", 1), ("false positives", r"false (?:positives?|alarms?)", "pieces.2", 1)],
    "dice": [("bars", r"(?:all )?(?:the )?bars|rolls|results", "bars", 1), ("expected rolls", r"expected(?: values?| rolls| amounts)?|curve|dots", "due", 1), ("dice", r"dice|die", "faces", 1)],
    "flips": [("line", r"line|path|share of heads|heads", "path", 0), ("expected value", r"expected value|true (?:value|chance)|goal(?: line)?|limit|yellow line", "goal_line", 0), ("other runs", r"other (?:runs|lines|paths)", "others", 0)],
    "means": [("sample means", r"(?:all )?(?:the )?(?:bars|sample means|means)", "bars", 1), ("bell curve", r"(?:bell|normal|purple) ?(?:curve|distribution)?|curve", "bell", 0), ("population", r"population|original|source", "source_area", 1), ("latest sample", r"(?:latest |last |one )?sample", "one", 1)],
    "several": [("first function", r"(?:first|blue) (?:curve|function|graph|line)|f", "curve", 0), ("second function", r"(?:second|yellow) (?:curve|function|graph|line)|g", "others.0", 0),
                ("third function", r"(?:third|purple) (?:curve|function|graph|line)|h", "others.1", 0), ("fourth function", r"(?:fourth|green) (?:curve|function|graph|line)|p", "others.2", 0), ("fifth function", r"(?:fifth|red) (?:curve|function|graph|line)|q", "others.3", 0), ("sixth function", r"(?:sixth|pink) (?:curve|function|graph|line)|r", "others.4", 0), ("seventh function", r"(?:seventh|teal) (?:curve|function|graph|line)|u", "others.5", 0), ("eighth function", r"(?:eighth|brown) (?:curve|function|graph|line)|v", "others.6", 0), ("crossings", r"crossings?|intersections?|(?:intersection|crossing|red) (?:points?|dots?)|points of intersection|where they (?:cross|meet|intersect)", "spots", 1),
                ("area", r"(?:shaded |green )?(?:area|region)(?: between.*)?", "shaded", 1)],
    "piecewise": [("ends", r"jumps?|gaps?|breaks?|holes?|open (?:circles?|dots?)|ends?", "rim full", 0)],
    "parametric": [("curve", r"(?:blue |whole |entire )?(?:curve|path|graph|line|heart|loop)", "whole", 0), ("point", r"(?:moving |red )?(?:point|dot)", "dot", 1), ("velocity", r"velocity(?: vector| arrow)?|arrow", "velocity", 1)],
    "polar": [("curve", r"(?:blue |whole |entire )?(?:curve|path|graph|line|rose|petals|cardioid|spiral|flower)", "whole", 0), ("point", r"(?:moving |red )?(?:point|dot)", "dot", 1), ("radius", r"radius|r|yellow line", "helper", 0)],
    "implicit": [("curve", r"(?:blue )?(?:curves?|graph|line|circle|ellipse|hyperbola|parabola|edge|boundary|equation)", "curves", 0), ("region", r"(?:shaded |green )?(?:region|area|solutions?|inside|overlap)", "filled", 1)],
    "contour": [("contours", r"(?:all )?(?:the )?(?:contours?|lines|contour lines|level curves|rings|curves)", "lines", 0), ("gradient", r"gradient(?: vector| arrow)?|(?:green )?arrow", "uphill", 1), ("point", r"(?:red )?(?:point|dot)", "handle.dot", 1)],
    "field": [("path", r"path|(?:yellow )?(?:line|curve)|trajectory|stream ?line|flow line|orbit", "track", 0), ("point", r"(?:red |starting )?(?:point|dot)", "handle.dot", 1)],
    "slopes": [("solution", r"solution(?: curve)?|path|(?:yellow )?(?:line|curve)", "track", 0), ("slopes", r"slopes?|slope (?:lines|marks|field)|dashes|(?:blue )?(?:marks|segments)", "dashes", 0), ("point", r"(?:red |starting )?(?:point|dot)", "handle.dot", 1)],
    "complex": [("z", r"z|(?:blue )?(?:arrow|number|vector)", "arrows.0", 1), ("f(z)", r"f ?\(z\)|f of z|image|result|output|yellow (?:arrow|vector)", "arrows.1", 1), ("grid", r"(?:moved |transformed |whole )?grid(?: ?lines)?", "grid", 0),
                ("angle", r"angle|argument|arc", "arc", 0), ("unit circle", r"(?:unit )?circle", "ring", 0)],
    "numberline": [("solutions", r"solutions?|(?:green |shaded )?(?:part|interval|region|line|segment|set|answer)", "shaded", 0), ("ends", r"ends?|end ?points?|dots?|circles?|boundar(?:y|ies)", "rim", 0), ("points", r"(?:all )?(?:the )?(?:points?|dots?|numbers?)", "beads", 1)],
    "fractal": [("orbit", r"orbit|path|steps|(?:white )?lines?", "orbit", 0)],
    "intervals": [("intervals", r"(?:all )?(?:the )?(?:confidence )?(?:intervals|good intervals|lines)", "good", 0), ("misses", r"misses|missed intervals|(?:bad|red|wrong) (?:intervals|ones|lines)", "bad", 0), ("true mean", r"(?:true |real )?(?:mean|value)|truth", "truth", 0)],
}


def find_pieces(visual, path: str) -> list:
    out = []
    for one in path.split():
        thing = visual
        for step in one.split("."):
            if isinstance(thing, dict):
                thing = thing.get(step)
            elif step.isdigit():
                thing = thing[int(step)] if int(step) < len(thing) else None
            else:
                thing = getattr(thing, step, None)
            if thing is None:
                break
        out += [one for one in (thing if isinstance(thing, list) else [thing]) if hasattr(one, "get_points")]
    return out


def table_key(visual) -> str:
    if visual.kind == "data":
        chart = getattr(visual, "chart", "")
        return {"spread": "spread", "scatter": "scatter"}.get(chart, chart)
    return getattr(visual, "about", visual.kind) if visual.kind == "sampling" else visual.kind


def space_targets(visual) -> list[Target]:
    """Arrows in space, traced as flat arrows where they appear on the screen."""
    from mathaide.pieces import arrow

    def flat(find):
        def run():
            tip = np.asarray(find(), float)
            return [arrow(visual.plane.to_screen(np.zeros(3)), visual.plane.to_screen(tip), 0.08)] if np.linalg.norm(tip) > 1e-9 else []
        return run
    names = {t[0]: t[1] for t in TABLE[visual.kind]}
    top = visual.solids[-1]
    if visual.kind == "vector":
        tips = visual.tips
        out = [Target(f"vector {n}", names[f"vector {n}"], flat(lambda t=t: t.value), True, top) for n, t in zip("uvwp", tips)]

        def result():
            if visual.many:
                return visual.total()
            u, v = tips[0].value, tips[1].value if visual.pair else np.zeros(3)
            a, b = visual.scales[0].value, visual.scales[1].value
            mode = visual.mode.value if visual.pair else "combine"
            return np.cross(u, v) if mode == "cross" else u @ v / max(u @ u, 1e-12) * u if mode == "dot" else a * u + b * v
        return out + ([Target("result", names["result"], flat(result), True, top)] if visual.pair or visual.many else [])

    def column(j):
        def run():
            tip = np.zeros(3)
            values = visual.current()[:, j]
            tip[:len(values)] = values
            return tip
        return run
    return [Target(f"{n}-hat", names[f"{n}-hat"], flat(column(j)), True, top) for j, n in enumerate("ijk"[:visual.size[1]])]


def bar_targets(visual, *pieces, noun=r"(?:bars?|rectangles?|strips?|boxes|box|slices?|columns?)") -> Callable:
    """Finds "the third bar", "the tallest bar", "bar 3"."""
    def find(phrase):
        m = re.fullmatch(rf"({NTH}|{MOST}|{LEAST}) {noun}|{noun} (?:number )?(\d+)", phrase)
        if not m:
            return None
        word = m[1] or f"{m[2]}th"

        def paths():
            every = outlines(*pieces)
            i = which(word, every, lambda p: np.ptp(p[:, 1]))
            return [] if i is None else [every[i]]
        if not paths():
            raise RequestError(f"There are only {len(outlines(*pieces))} here.")
        return Target(phrase, "", paths, True, pieces[-1])
    return find


def named_target(visual, phrase: str) -> Target | None:
    """A bar, point or slice called by its own name."""
    names = [n.lower() for n in getattr(visual, "names", None) or []]
    bare = re.sub(r"^(?:bars?|slices?|points?) (?:for |of |called |named )?(?:the )?| (?:bars?|slices?|points?|columns?|wedges?)$", "", phrase)
    i = next((i for i, n in enumerate(names) if bare in (n, n.rstrip("s"), n + "s")), None)
    if table_key(visual) == "pie":
        if i is None and (m := re.fullmatch(rf"({NTH}|{MOST}|{LEAST}) (?:slice|piece|share|wedge)|slice (\d+)", phrase)):
            i = which(m[1] or f"{m[2]}th", list(visual.numbers), float)
        if i is not None:
            return Target(f"{phrase}", "", lambda: outlines(visual.slices[i]), True, visual.slices[-1])
    elif i is not None and table_key(visual) in ("bars", "line"):
        def paths():
            plane, v = visual.plane, visual.shown.value[i] * visual.reveal
            if table_key(visual) == "line":
                return dots(plane.to_screen(i + 1, v)) if plane.shows(i + 1, v) else []
            return visual.bar(i + 0.64, i + 1.36, min(v, 0), max(v, 0))
        return Target(f"{phrase}", "", paths, True, visual.words)
    return None


def common_targets(visual) -> list[Target]:
    plane = visual.plane
    out = []
    if hasattr(plane, "x0"):
        def axis(k):
            def run():
                ends = ((plane.x0, 0), (plane.x1, 0)) if k == 0 else ((0, plane.y0), (0, plane.y1))
                return plane.line(*ends)
            return run
        out += [Target("x axis", r"x[- ]?axis|horizontal axis", axis(0), above=visual.heading), Target("y axis", r"y[- ]?axis|vertical axis", axis(1), above=visual.heading)]
        for t in out:
            t.above = plane.labels
    out += [piece("formula", r"(?:formulas?|equations?|maths|working)", visual.formula_main, visual.formula_built, filled=True), piece("title", r"title|heading", visual.heading, filled=True),
            piece("notes", r"notes?|numbers on the right", visual.notes, filled=True)]
    return out


def targets(visual) -> list[Target]:
    if isinstance(visual, Shapes):
        return [*shape_targets(visual), *common_targets(visual)]
    out = []
    if visual.kind in ("vector", "matrix") and hasattr(visual.plane, "theta"):
        out = space_targets(visual)
    else:
        for name, words, path, filled in getattr(visual, "parts_called", None) or TABLE.get(table_key(visual), []):
            if found := find_pieces(visual, path):
                out.append(piece(name, words, *found, filled=bool(filled)))
    if visual.uses_function and hasattr(visual, "curve"):
        out.append(piece("curve", r"(?:blue |whole |entire |original |real |actual )?(?:curve|function|graph|parabola|plot|line|wave|f|f\(x\)|f of x|sine wave|sine|cosine)", visual.curve))
    return [*out, *common_targets(visual)]


def find_target(visual, phrase: str) -> Target | None:
    """What a phrase such as "circle's circumference" refers to."""
    phrase = re.sub(r"^(?:(?:the|its|this|that|my|whole|entire|all|all of|a|an|any|1 of|each|every)(?: of)? )+", "", phrase.strip(" ,."))
    bars = {"riemann": "above below", "bars": "rising falling", "histogram": "bars", "dice": "bars", "means": "bars"}.get(table_key(visual))
    if found := named_target(visual, phrase):
        return found
    if bars and (found := bar_targets(visual, *find_pieces(visual, bars))(phrase)):
        return found
    if isinstance(visual, Shapes) and not isinstance(visual.shape, Group):  # "the circle's radius", "the radius of the circle"
        own = "(?:" + "|".join([*(re.sub(r"\?P<\w+>", "?:", p) for p in shape_names(visual.shape)), "shape", "it"]) + ")"
        phrase = re.sub(rf"^{own}(?:'s?) |(?<=\w) (?:of|on|in|around|inside) (?:the |this |a )?{own}(?:'s)?$", "", phrase)
        phrase = re.sub(rf"^{own} (?=\w)", "", phrase)
    else:
        phrase = re.sub(r"(?<=\w) (?:of|on|in) (?:the |this )?(?:graph|chart|plot|picture|matrix|curve|function)$", "", phrase)
    return next((t for t in targets(visual) if re.fullmatch(t.words, phrase)), None)


def highlightable(visual) -> str:
    names = [t.name for t in targets(visual) if t.name and t.paths() and t.name not in ("title", "notes", "formula", "x axis", "y axis")]
    return ", ".join(names[:7])
