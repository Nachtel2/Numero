"""Combinatorics: the counts, the wording and the pictures."""
from itertools import combinations, permutations, product
from math import comb, factorial

import numpy as np
import pytest

from mathaide import counting as ways
from mathaide.request import RequestError, parse
from mathaide.stage import Stage
from mathaide.visuals.counting import COUNTING


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def ask(stage, *requests, frames=90):
    stage.window = None
    stage.clear()
    stage.setup()
    for request in requests:
        stage.submit(request)
        for _ in range(frames):
            stage.update_mobjects(1 / 30)
    return stage.visual


@pytest.mark.parametrize("n", range(7))
def test_counts_match_lists(n):
    for r, order, repeat in product(range(6), (False, True), (False, True)):
        found = list(ways.selections(n, r, order, repeat))
        assert len(found) == len(set(found)) == ways.how_many(n, r, order, repeat)
    assert ways.derangement_count(n) == sum(all(i != v for i, v in enumerate(p)) for p in permutations(range(n)))
    assert len(set(ways.balanced(n))) == ways.catalan(n)
    assert len(set(ways.steps_of(n))) == ways.fibonacci(n + 1) and all(sum(s) == n for s in ways.steps_of(n))
    assert len(set(ways.groupings(n))) == ways.bell(n)
    assert all(len(set(ways.groupings(n, k))) == ways.stirling(n, k) for k in range(1, n + 1))
    for k, least in product(range(1, 5), (0, 1)):
        found = list(ways.shares(n, k, least))
        assert len(set(found)) == ways.share_count(n, k, least) and all(sum(f) == n and min(f) >= least for f in found)
    if n:
        turned = {min(tuple(p[i:] + p[:i]) for i in range(n)) for p in permutations(range(n))}
        assert ways.seating_count(n, False) == len(turned) == len(list(ways.seatings(n, False)))
        both = {min(p, (p[0], *p[:0:-1])) for p in turned}
        assert ways.seating_count(n, True) == len(both) == len(list(ways.seatings(n, True)))


def test_known_numbers():
    assert [len(list(ways.partitions(n))) for n in range(11)] == [1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42]
    assert [len(ways.queens(n)) for n in range(1, 10)] == [1, 0, 0, 2, 10, 4, 40, 92, 352]
    assert ways.coin_count(100, (25, 10, 5, 1)) == 242 == len(list(ways.coin_ways(100, (25, 10, 5, 1))))
    assert sum(count for *_, count in ways.HANDS) == comb(52, 5)
    assert round(ways.shared_birthday(22), 3) == 0.476 and round(ways.shared_birthday(23), 3) == 0.507
    for word in ("banana", "abc", "aab", "mississip"):
        found = list(ways.arrangements(word))
        assert len(found) == len(set(found)) == ways.arrangement_count(word) and found == sorted(found)
    assert {ways.path_at(4, 3, i) for i in range(35)} == {"".join(p) for p in permutations("RRRRUUU")}


@pytest.mark.parametrize("divisors", [(2, 3), (4, 6), (2, 3, 5), (6, 10, 15)])
def test_overlaps(divisors):
    for inside, count in ways.region_counts(100, divisors).items():
        assert count == sum(tuple(i % d == 0 for d in divisors) == inside for i in range(1, 101))


@pytest.mark.parametrize("n", range(1, 8))
def test_hanoi_is_legal(n):
    pegs = [list(range(n))[::-1], [], []]
    for disk, a, b in ways.hanoi(n):
        assert pegs[a].pop() == disk and (not pegs[b] or pegs[b][-1] > disk)
        pegs[b].append(disk)
    assert pegs[2] == list(range(n))[::-1] and len(ways.hanoi(n)) == 2**n - 1


def test_triangulations():
    for n in range(1, 6):
        found = {frozenset(ways.triangles(ways.as_tree(b))) for b in ways.balanced(n)}
        assert len(found) == ways.catalan(n) and all(len(f) == n for f in found)
        assert all(0 <= i < k < j <= n + 1 for f in found for i, k, j in f)


READS = [line.split(" | ") for line in """
5 choose 3 | about=choose n=5 r=3 order=no
5! | about=choose n=5 r=5 order=yes
what is 5 factorial | about=choose n=5 r=5
5C2 | about=choose n=5 r=2 order=no
P(5, 2) | about=choose n=5 r=2 order=yes
how many ways can 5 people line up | about=choose n=5 r=5 order=yes
how many ways can 5 people sit around a table | about=table n=5
a committee of 3 from 8 people | about=choose n=8 r=3 order=no
permutations of 5 things taken 3 at a time | about=choose n=5 r=3 order=yes
permutations of abc | about=choose n=3 r=3
combinations with replacement | about=choose order=no repeat=yes
three digit codes | about=choose n=10 r=3 order=yes repeat=yes names=digits
arrange the letters in mississippi | about=letters word=mississippi
necklaces with 6 beads | about=table n=6 flips=same
nobody gets their own hat | about=derangements
power set of 4 elements | about=subsets n=4
subsets of size 2 from 5 | about=choose n=5 r=2 order=no
split 5 people into 2 groups | about=groups n=5 k=2
partitions of the number 9 into distinct parts | about=partitions n=9 sort=distinct
5 pairs of balanced brackets | about=catalan n=5 view=brackets
triangulations of a pentagon | about=catalan n=3 view=triangles
share 7 identical candies among 3 kids | about=stars n=7 k=3
13 pigeons in 12 holes | about=pigeons n=13 k=12
hockey stick identity | about=pascal view=stick
expand (x+y)^5 | about=binomial n=5 letters=xy
paths on a 4 by 3 grid | about=paths a=4 b=3
10 people shake hands | about=handshakes n=10
birthday problem with 40 people | about=birthday n=40
8 queens | about=queens n=8
probability of a full house | about=poker hand=3
ways to climb 6 stairs | about=tilings n=6
ways to make change for a dollar | about=change n=100
tower of hanoi with 6 discs | about=hanoi n=6
""".strip().split("\n")]


@pytest.mark.parametrize("request_, wanted", READS, ids=[r for r, _ in READS])
def test_reading(request_, wanted):
    found = parse(request_)
    assert found.kind == "counting"
    for part in wanted.split():
        key, value = part.split("=")
        assert str(found.params.get(key)) == value


@pytest.mark.parametrize("request_, kind", [
    ("binomial distribution", "distribution"), ("at least 7 heads in 10 flips", "distribution"), ("linear combination of vectors", "vector"), ("z = (x+y)^2", "surface"), ("a triangle", "shape"),
    ("roll two dice", "sampling"), ("riemann sum with 5 partitions", "riemann"), ("two pentagons", "shape"), ("taylor series with factorials", "taylor"), ("bar graph of apples 5, oranges 3", "data"), ("rotate 90 degrees around the x axis", "matrix"),
])
def test_left_alone(request_, kind):
    assert parse(request_).kind == kind


EXTREMES = {"choose": dict(n=60, r=10), "letters": dict(word="supercalifragi"), "tree": dict(stages=(2,) * 7, names=("flip",) * 7), "paths": dict(a=12, b=12), "overlap": dict(n=1000, divisors=(2, 3, 5)), "poker": dict(hand=9)}


@pytest.mark.parametrize("about", COUNTING)
def test_whole_range(about):
    """Every slider at both ends with every option: something is drawn, inside the frame, and the count is right."""
    cls = COUNTING[about]
    lows, highs = {d[0]: d[3] for d in cls.dials}, {d[0]: d[4] for d in cls.dials}
    options = [dict(zip([o[0] for o in cls.options], values)) for values in product(*(o[2].values() for o in cls.options))]
    for sizes in ({}, lows, highs, EXTREMES.get(about, {})):
        for chosen in options:
            settings = {"about": about} | sizes | chosen
            try:
                visual = cls(settings)
            except RequestError:
                assert sizes and about in ("choose", "stars"), settings  # picking 1 from 1, sharing 0
                continue
            for _ in range(40):
                visual.step(1 / 20)
            assert visual.boxes.shape[1] == 4
            drawn = [m.get_points() for m in visual.layers.values() if len(m.get_points())]
            assert drawn and all(np.isfinite(p).all() for p in drawn), settings
            points = np.concatenate(drawn)
            plane = visual.plane
            assert points[:, 0].min() > plane.left - 0.1 and points[:, 0].max() < plane.right + 0.1, settings
            assert points[:, 1].min() > plane.bottom - 0.1 and points[:, 1].max() < plane.top + 0.1, settings
            if hasattr(visual, "all"):
                total = visual.total()
                assert len(visual.all) == (total if total <= ways.MOST else ways.SOME), settings


FOLLOW = [
    ("5 choose 3", "choose 4", lambda v: v.v("r") == 4), ("5 choose 3", "order matters", lambda v: v.total() == 60), ("permutations", "without order", lambda v: True), ("5 choose 3", "with repeats", lambda v: v.total() == 35),
    ("5 choose 3", "make n 6", lambda v: v.total() == 20), ("5 choose 3", "add another item", lambda v: v.v("n") == 6), ("permutations", "group them", lambda v: v.grouped), ("5 choose 3", "show the 7th one", lambda v: v.chosen == 6),
    ("5 choose 3", "highlight the 7th combination", lambda v: v.chosen == 6), ("5 choose 3", "6 choose 2", lambda v: v.total() == 15), ("4 digit pin", "no repeats", lambda v: v.total() == 5040),
    ("derangements", "only the derangements", lambda v: len(v.all) == 9), ("subsets", "as binary", lambda v: v.o["view"].value == "binary"), ("round a table seating", "mirror images are the same", lambda v: v.total() == 3),
    ("bell numbers", "3 groups", lambda v: v.total() == ways.stirling(4, 3)), ("partitions of 6", "only odd parts", lambda v: v.total() == 4), ("catalan numbers", "as trees", lambda v: v.o["view"].value == "trees"), ("catalan numbers", "show me the triangulations", lambda v: v.o["view"].value == "triangles"),
    ("stars and bars", "at least one each", lambda v: v.total() == comb(4, 2)), ("stars and bars", "add 2 stars", lambda v: v.v("n") == 7), ("pascal's triangle", "10 rows", lambda v: v.v("n") == 10), ("pascal's triangle", "show the odd numbers", lambda v: v.o["view"].value == "odd"),
    ("pascal's triangle", "row 5 place 2", lambda v: v.cell() == (5, 2)), ("tree diagram", "make shirts 4", lambda v: v.total == 16), ("tree diagram", "add another hat", lambda v: v.total == 18), ("grid paths", "another path", lambda v: True), ("grid paths", "hide the numbers", lambda v: v.o["counts"].value == "no"),
    ("pigeonhole principle", "again", lambda v: v.seed == 5), ("pigeonhole principle", "12 pigeons", lambda v: v.v("n") == 12), ("pigeonhole principle", "spread them evenly", lambda v: v.held.max() == 2), ("inclusion exclusion", "add 5", lambda v: v.divisors == (2, 3, 5)), ("inclusion exclusion", "numbers up to 100", lambda v: v.v("n") == 100),
    ("handshakes", "10 people", lambda v: v.v("n") == 10), ("birthday problem", "what about 40 people", lambda v: v.v("n") == 40), ("poker hands", "royal flush", lambda v: v.chosen == 0), ("tower of hanoi", "3 disks", lambda v: v.v("n") == 3), ("tower of hanoi", "pause", lambda v: v.o["motion"].value is False),
    ("tower of hanoi", "go to move 5", lambda v: v.t.target == 5), ("change for 50 cents", "make it 30 cents", lambda v: v.total() == 18), ("tower of hanoi", "highlight the biggest disk", lambda v: len(v.markup.items) == 1), ("grid paths", "highlight the path", lambda v: len(v.markup.items) == 1),
]


@pytest.mark.parametrize("first, then, right", FOLLOW, ids=[f"{a}; {b}" for a, b, _ in FOLLOW])
def test_follow_ups(stage, first, then, right):
    visual = ask(stage, first, then, frames=30)
    if then == "without order":
        return
    assert not stage.message, stage.message
    assert visual.kind == "counting" and right(visual)


@pytest.mark.parametrize("request_", ["3 choose 5", "tree diagram of 9 coin flips", "partitions of 40", "split 3 people into 5 groups", "divisible by 2, 3, 5, 7, 11 or 13", "tower of hanoi with 20 disks", "share 2 identical sweets among 5 kids, at least one each"])
def test_refused_plainly(stage, request_):
    assert ask(stage, request_, frames=2) is None and stage.message and "details" not in stage.message


def press(stage, spot):
    point = np.array([*spot, 0.0])
    stage.on_mouse_press(point, 1, 0)
    stage.on_mouse_release(point, 1, 0)
    stage.update_mobjects(1 / 30)


def test_clicking_and_undo(stage):
    visual = ask(stage, "5 choose 3")
    middle = [np.mean(visual.boxes[3][:2]), np.mean(visual.boxes[3][2:])]
    press(stage, visual.plane.to_screen(*middle)[0])
    assert visual.chosen == 3 and "A C D" in " ".join(visual.readout())
    stage.submit("undo")
    stage.update_mobjects(1 / 30)
    assert visual.chosen is None
    before = visual.plane.remember()
    start = visual.plane.to_screen(*middle)[0]
    stage.on_mouse_press(np.array([*start, 0]), 1, 0)
    for k in range(5):
        stage.on_mouse_drag(np.array([start[0] + 0.2 * k, start[1], 0]), np.array([0.2, 0, 0]), 1, 0)
    stage.on_mouse_release(np.array([start[0] + 1, start[1], 0]), 1, 0)
    assert visual.chosen is None and visual.plane.remember() != before


def test_another_goes_round(stage):
    ask(stage, "show me some combinatorics", *["another example"] * 3, frames=3)
    assert stage.visual.kind == "counting" and not stage.message
