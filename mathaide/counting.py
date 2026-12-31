"""Combinatorics: listing the ways to do something, counting them, and reading requests for it.

No drawing here; see visuals/counting.py.
"""
from __future__ import annotations

import re
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, islice, permutations, product
from math import ceil, comb, factorial, lcm, perm, prod

MOST = 250  # how many ways are drawn at once...
SOME = 60   # ...or, when there are more than that, how many to show the start of


class CountError(ValueError):
    """What was asked for can't be shown; the message is shown to the user."""


# ---- Listing ----------------------------------------------------------------

def selections(n: int, r: int, order: bool, repeat: bool):
    """Every way to pick r of n things, as tuples of numbers from 0."""
    if order:
        return product(range(n), repeat=r) if repeat else permutations(range(n), r)
    return combinations_with_replacement(range(n), r) if repeat else combinations(range(n), r)


def how_many(n: int, r: int, order: bool, repeat: bool) -> int:
    if order:
        return n**r if repeat else perm(n, r)
    if repeat:
        return comb(n + r - 1, r) if n else int(r == 0)
    return comb(n, r)


def arrangements(word: str):
    """The different orders of a word's letters, alphabetically."""
    letters = sorted(word)
    while True:
        yield tuple(letters)
        i = next((i for i in range(len(letters) - 2, -1, -1) if letters[i] < letters[i + 1]), None)
        if i is None:
            return
        j = next(j for j in range(len(letters) - 1, i, -1) if letters[j] > letters[i])
        letters[i], letters[j] = letters[j], letters[i]
        letters[i + 1:] = letters[:i:-1]


def repeats(word: str) -> list[tuple[str, int]]:
    return [(c, word.count(c)) for c in dict.fromkeys(word)]


def arrangement_count(word: str) -> int:
    return factorial(len(word)) // prod(factorial(k) for _, k in repeats(word))


def seatings(n: int, flips: bool):
    """Orders round a circle, starting from person 0; with `flips`, a mirror image is the same."""
    return ((0, *rest) for rest in permutations(range(1, n)) if not flips or n < 3 or rest[0] < rest[-1])


def seating_count(n: int, flips: bool) -> int:
    return factorial(n - 1) // (2 if flips and n > 2 else 1)


def fixed(order) -> list[int]:
    return [i for i, v in enumerate(order) if i == v]


def derangement_count(n: int) -> int:
    before, now = 1, 0  # for 0 things, and for 1
    for k in range(2, n + 1):
        before, now = now, (k - 1) * (now + before)
    return now if n else 1


def groupings(n: int, k: int = 0):
    """Ways to split n things into groups (k of them if given): the group each one is in."""
    def grow(done, used):
        if len(done) == n:
            if not k or used == k:
                yield tuple(done)
            return
        for g in range(used + 1):
            if not k or max(used, g + 1) <= k <= max(used, g + 1) + n - len(done) - 1:
                yield from grow([*done, g], max(used, g + 1))
    return grow([], 0)


@lru_cache(None)
def stirling(n: int, k: int) -> int:
    return int(n == k) if n == 0 or k == 0 else k * stirling(n - 1, k) + stirling(n - 1, k - 1)


def bell(n: int) -> int:
    return sum(stirling(n, k) for k in range(n + 1))


def partitions(n: int, most: int | None = None):
    """Ways to write n as a sum, largest part first."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, most or n), 0, -1):
        for rest in partitions(n - first, first):
            yield (first, *rest)


def balanced(n: int):
    """Every row of n ups and n downs that never goes below the start."""
    def grow(s, up, down):
        if len(s) == 2 * n:
            yield s
            return
        if up < n:
            yield from grow(s + "(", up + 1, down)
        if down < up:
            yield from grow(s + ")", up, down + 1)
    return grow("", 0, 0)


def catalan(n: int) -> int:
    return comb(2 * n, n) // (n + 1)


def as_tree(brackets: str):
    """(left, right) for the binary tree a row of brackets stands for; None for an empty one."""
    if not brackets:
        return None
    depth = 0
    for i, c in enumerate(brackets):
        depth += 1 if c == "(" else -1
        if depth == 0:
            return as_tree(brackets[1:i]), as_tree(brackets[i + 1:])


def tree_size(tree) -> int:
    return 0 if tree is None else 1 + tree_size(tree[0]) + tree_size(tree[1])


def triangles(tree, i: int = 0) -> list[tuple[int, int, int]]:
    """The triangles that cut up a polygon, for the same tree."""
    if tree is None:
        return []
    left, right = tree
    k = i + 1 + tree_size(left)
    return [(i, k, i + 1 + tree_size(tree)), *triangles(left, i), *triangles(right, k)]


def shares(n: int, k: int, least: int = 0):
    """Ways to share n alike things among k, each getting at least `least`."""
    if k == 1:
        if n >= least:
            yield (n,)
        return
    for first in range(n - least * (k - 1), least - 1, -1):
        for rest in shares(n - first, k - 1, least):
            yield (first, *rest)


def share_count(n: int, k: int, least: int = 0) -> int:
    n -= least * k
    return comb(n + k - 1, k - 1) if n >= 0 else 0


def steps_of(n: int):
    """Ways to make a length n from 1s and 2s."""
    if n == 0:
        yield ()
    if n >= 1:
        for rest in steps_of(n - 1):
            yield (1, *rest)
    if n >= 2:
        for rest in steps_of(n - 2):
            yield (2, *rest)


def fibonacci(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def coin_ways(amount: int, coins: tuple[int, ...]):
    """Ways to pay an amount: how many of each coin."""
    if len(coins) == 1:
        if amount % coins[0] == 0:
            yield (amount // coins[0],)
        return
    for k in range(amount // coins[0], -1, -1):
        for rest in coin_ways(amount - k * coins[0], coins[1:]):
            yield (k, *rest)


def coin_count(amount: int, coins) -> int:
    ways = [1] + [0] * amount
    for coin in coins:
        for a in range(coin, amount + 1):
            ways[a] += ways[a - coin]
    return ways[amount]


def path_at(across: int, up: int, index: int) -> str:
    """The index-th shortest way over a grid, as R and U, alphabetically."""
    out = ""
    while across or up:
        first = comb(across + up - 1, up) if across else 0  # how many start with R
        if index < first:
            out, across = out + "R", across - 1
        else:
            out, up, index = out + "U", up - 1, index - first
    return out


@lru_cache(16)
def queens(n: int) -> tuple:
    """Ways to put n queens on a board with none attacking another: the row in each column."""
    out = []

    def place(rows, down, rise):
        if len(rows) == n:
            out.append(rows)
            return
        c = len(rows)
        for r in range(n):
            if r not in rows and r + c not in down and r - c not in rise:
                place((*rows, r), down | {r + c}, rise | {r - c})
    place((), frozenset(), frozenset())
    return tuple(out)


@lru_cache(16)
def hanoi(n: int) -> tuple[tuple[int, int, int], ...]:
    """The moves of the Tower of Hanoi: (disk from 0 the smallest, from peg, to peg)."""
    def move(k, a, b, c):
        return [] if k < 0 else [*move(k - 1, a, c, b), (k, a, c), *move(k - 1, b, a, c)]
    return tuple(move(n - 1, 0, 1, 2))


def shared_birthday(people: int, days: int = 365) -> float:
    return 1 - prod((days - k) / days for k in range(people)) if people <= days else 1.0


def region_counts(limit: int, divisors) -> dict[tuple[bool, ...], int]:
    """How many of 1 to `limit` are multiples of exactly which divisors."""
    out = dict.fromkeys(product((False, True), repeat=len(divisors)), 0)
    for chosen in out:
        rest = [d for d, yes in zip(divisors, chosen) if not yes]
        base = lcm(*(d for d, yes in zip(divisors, chosen) if yes))
        out[chosen] = sum((-1) ** k * (limit // lcm(base, *extra)) for k in range(len(rest) + 1) for extra in combinations(rest, k))
    return out


HANDS = [  # name, five cards, how the count is made, the count
    ("Royal flush", "A♠ K♠ Q♠ J♠ 10♠", r"4", 4),
    ("Straight flush", "9♥ 8♥ 7♥ 6♥ 5♥", r"10 \times 4 - 4", 36),
    ("Four of a kind", "8♠ 8♥ 8♦ 8♣ K♦", r"13 \times 48", 13 * 48),
    ("Full house", "Q♠ Q♥ Q♦ 7♣ 7♠", r"13\binom{4}{3} \times 12\binom{4}{2}", 13 * comb(4, 3) * 12 * comb(4, 2)),
    ("Flush", "K♦ J♦ 8♦ 6♦ 2♦", r"4\binom{13}{5} - 40", 4 * comb(13, 5) - 40),
    ("Straight", "10♣ 9♦ 8♠ 7♥ 6♣", r"10 \times 4^5 - 40", 10 * 4**5 - 40),
    ("Three of a kind", "5♠ 5♥ 5♣ K♦ 9♠", r"13\binom{4}{3}\binom{12}{2} \times 4^2", 13 * comb(4, 3) * comb(12, 2) * 16),
    ("Two pair", "J♥ J♣ 4♠ 4♦ A♣", r"\binom{13}{2}\binom{4}{2}^2 \times 44", comb(13, 2) * comb(4, 2) ** 2 * 44),
    ("One pair", "A♥ A♣ 10♠ 7♦ 3♣", r"13\binom{4}{2}\binom{12}{3} \times 4^3", 13 * comb(4, 2) * comb(12, 3) * 64),
    ("Nothing", "K♠ Q♦ 9♥ 6♣ 2♠", r"\left(\binom{13}{5} - 10\right)(4^5 - 4)", (comb(13, 5) - 10) * (4**5 - 4)),
]


# ---- Reading requests -------------------------------------------------------

THINGS = (r"(?:people|persons?|friends?|students?|guests?|players?|kids|children|men|women|teams?|items?|things?|objects?|books?|letters?|numbers?|elements?|cards?|colou?rs?|balls?|marbles?|"
          r"cand(?:y|ies)|sweets?|cookies|apples|members?|toys|flavou?rs?|toppings?|options?|choices?|symbols?|digits?|coins?|stars?|dots?|chairs?|seats?|sets?|beads?|flowers?|animals?|dogs?|cats?|runners?|horses?|songs?|gifts?|presents?|hats?|disks?|discs?|rings?)")
BINS = r"(?:kids|children|people|friends|boxes|bins|groups?|bags|baskets|buckets|bowls|jars|cups|parts?|variables|pockets|plates|students|teams|blocks?|piles?|subsets?|holes?|cages|rooms|urns|shelves)"
HAND_WORDS = [(r"royal flush", 0), (r"straight flush", 1), (r"(?:4|four) of a kind|quads", 2), (r"full house", 3), (r"flush", 4), (r"(?<!a )straight(?= hands?| in poker|$)|a straight in", 5), (r"(?:3|three) of a kind|trips", 6), (r"(?:2|two) pairs?", 7), (r"(?:1|one) pair|a pair of cards", 8)]


class Said:
    """A request, and the numbers in it."""

    def __init__(self, s: str):
        self.s = f" {re.sub(r'[ ]+', ' ', s).strip()} "

    def __call__(self, pattern: str):
        return re.search(pattern, self.s)

    def of(self, words: str) -> int | None:
        """The number in "7 disks", "disks = 7" or "a pile of 7"."""
        m = self(rf"\b(\d+)[- ]?(?:\w+ )?(?:{words})\b") or self(rf"\b(?:{words}) (?:(?:of|is|to|with|size|number|length|number of) |= ?)*(\d+)\b")
        return int(m[1]) if m else None

    def numbers(self) -> list[int]:
        return [int(v) for v in re.findall(r"(?<![\d.])\d+(?![\d.]*\d)", self.s)]

    def only(self) -> int | None:
        found = self.numbers()
        return found[0] if len(found) == 1 else None


def filled(about: str, **settings) -> tuple[str, dict]:
    return "counting", {"about": about} | {k: v for k, v in settings.items() if v is not None}


def pair(said: Said, a: str, b: str) -> tuple[int | None, int | None]:
    """Two sizes, by name or simply in order."""
    first, second = said.of(a), said.of(b)
    found = said.numbers()
    if len(found) == 2 and (first is None or second is None):
        return found[0], found[1]
    return (first if first is not None or second is not None else said.only()), second


def read_counting(s: str) -> tuple[str, dict] | None:
    """(kind, params) for a request about counting; None for anything else."""
    said = Said(s)
    if said(r"\b(?:taylor|maclaurin|fourier|riemann|integrals?|derivatives?|tangents?|limits?)\b"):
        return None
    if said(r"\bhanoi\b"):
        return filled("hanoi", n=said.of(r"disks?|discs?|rings?|layers?|pieces") or said.only())
    if said(r"\bbirthdays?\b"):
        return filled("birthday", n=said.of(r"people|persons?|students?|friends?|guests?") or said.only())
    if said(r"\bpigeon"):
        n, k = pair(said, r"pigeons?|birds?|people|things?|items?|objects?", r"holes?|pigeon ?-?holes?|boxes|cages|nests")
        return filled("pigeons", n=n, k=k)
    if said(r"\bpascal\b|\bpascals\b|\bhockey ?-?stick\b"):
        view = "stick" if said(r"\bhockey|\bstick") else "odd" if said(r"\b(?:odd|even|sierpi\w+|mod(?:ulo)? 2|pattern)\b") else "sums" if said(r"\bsums?\b|\btotals?\b") else None
        return filled("pascal", n=said.of(r"rows?|layers?|levels?") or said.only(), view=view)
    if said(r"\bbinomial (?:theorem|expansions?|formula|identity)\b") or said(r"\b(?:expand|expansion)\b.*\( ?[a-z] ?[+] ?[a-z] ?\) ?\^") or said(r"\( ?a ?\+ ?b ?\) ?\^ ?\d"):
        letters = said(r"\( ?([a-z]) ?\+ ?([a-z]) ?\) ?\^ ?(\d+)")
        return filled("binomial", n=int(letters[3]) if letters else said.of(r"n|power|degree") or said.only(), letters=letters[1] + letters[2] if letters else None)
    if said(r"\bcatalan\b|\bbalanced (?:brackets?|parenthes[ei]s)\b|\btriangulations?\b|\bdyck\b|\bmountain ranges?\b|\bbinary trees?\b"):
        view = ("brackets" if said(r"\bbrackets?\b|\bparenthes") else "triangles" if said(r"\btriangulat|\bpolygons?\b") else "trees" if said(r"\btrees?\b") else "mountains" if said(r"\bdyck\b|\bmountains?\b") else None)
        n = said.of(r"pairs?|nodes?|catalan numbers?|mountains?|brackets|parentheses|peaks?") or said.only()
        sides = next((k for k, name in {4: "square", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon"}.items() if said(rf"\b{name}s?\b")), said.of(r"sides?|sided|gon|polygon"))
        return filled("catalan", n=sides - 2 if view == "triangles" and sides else n, view=view)
    if said(r"\b(?:lattice|grid|shortest|manhattan|taxi ?cab) (?:paths?|routes?|walks?)\b|\b(?:paths?|routes?|ways?)\b.*\b(?:grid|city blocks|lattice)\b"):
        size = said(r"\b(\d+) ?(?:x|by|\*|times) ?(\d+)\b")
        return filled("paths", a=int(size[1]) if size else said.of(r"right|across|east|wide|blocks across"), b=int(size[2]) if size else said.of(r"up|north|tall|high|blocks up"))
    if said(r"\bstars? (?:and|&|n) bars?\b|\b\d+ stars?\b.*\b\d+ (?:bars?|dividers?)\b") or said(rf"\b(?:shar\w+|distribut\w+|giv\w+|hand\w*(?: out)?|divid\w+|split\w*|put\w*|plac\w+|ways)\b.*\b(?:identical|alike|same|indistinguishable|cand(?:y|ies)|sweets|cookies|stars|marbles|balls|coins|apples)\b.*\b(?:between|among|amongst|into|in|to|with)\b.*\b\d+ {BINS}\b"):
        n, k = pair(said, r"stars?|identical \w+|alike \w+|cand(?:y|ies)|sweets|cookies|marbles|balls|coins|apples|things?|items?|objects?", rf"bars?|{BINS}")
        if said(r"\bbars?\b") and said.of(r"bars?") is not None and k == said.of(r"bars?"):
            k += 1  # one more group than there are bars
        return filled("stars", n=n, k=k, least="one" if said(r"\bat least (?:1|one)\b|\beach gets (?:1|one|some)\b|\bnone empty\b|\bno(?:body|ne| one) (?:left out|empty)\b") else "any")
    if said(r"\binclusion\b.*\bexclusion\b") or said(r"\b(?:divisible by|multiples of|divides? by)\b.*\b\d+\b.*\b(?:or|and|nor)\b"):
        by = said(r"\b(?:divisible by|multiples of|divides? by) ((?:\d+(?:,? ?(?:or|and|nor|,) ?)?)+)")
        divisors = [int(v) for v in re.findall(r"\d+", by[1])] if by else None
        limit = said(r"\b(?:up to|below|under|to|less than|first|within) (\d+)\b")
        if divisors and (not 2 <= len(divisors) <= 5 or min(divisors) < 2 or max(divisors) > 100 or len(set(divisors)) < len(divisors)):
            raise CountError("I can compare multiples of two to five different numbers from 2 to 100.")
        return filled("overlap", divisors=tuple(divisors) if divisors else None, n=int(limit[1]) if limit else None)
    if said(r"\bhand ?-?shakes?\b|\bshakes? hands?\b|\bcomplete graphs?\b|\bround ?-?robin\b|\bclinks?\b"):
        return filled("handshakes", n=said.of(r"people|persons?|guests?|friends?|teams?|players?|points?|dots?|vertices|nodes|corners") or said.only())
    if said(r"\bderange\w*\b|\bhat ?-?check\b|\bsecret santa\b|\b(?:nobody|no ?-?one|none)\b.*\b(?:gets?|has|have|takes?|in)\b.*\b(?:own|right|original)\b"):
        return filled("derangements", n=said.of(THINGS) or said.only())
    if said(r"\b(?:a?round|at) (?:a|the|1)(?: (?:round|circular))? ?table\b|\bcircular (?:permutations?|arrangements?|orders?|seatings?)\b|\bnecklaces?\b|\bbracelets?\b|\bround table\b|\b(?:in|around|round) a (?:circle|ring)\b.*\b(?:ways|sit|seat|arrang\w+)\b|\b(?:ways|sit|seat|arrang\w+)\b.*\b(?:in|around|round) a (?:circle|ring)\b"):
        return filled("table", n=said.of(THINGS) or said.only(), flips="same" if said(r"\bnecklaces?\b|\bbracelets?\b|\bflip|\bmirror|\breflect") else "different")
    if said(r"\bqueens\b"):
        return filled("queens", n=said.of(r"queens") or said.only())
    if said(r"\bpoker\b|\broyal flush\b|\bstraight flush\b|\bfull house\b|\b[34] of a kind\b|\b(?:cards?|poker) hands?\b"):
        return filled("poker", hand=next((i for words, i in HAND_WORDS if said(rf"\b(?:{words})\b")), None))
    if said(r"\bdomino(?:es|s)?\b|\btilings?\b|\bfibonacci (?:numbers?|sequence|til\w+)\b|\bfibonacci\b(?! spiral)|\bclimb\w*\b.*\b(?:stairs?|steps?|staircase)\b|\bstair ?case\b"):
        return filled("tilings", n=said.of(r"long|length|squares?|stairs?|steps?|wide|cells?|fibonacci numbers?|staircase") or (int(m[1]) if (m := said(r"\b(?:1|2) ?(?:x|by) ?(\d+)\b")) else said.only()))
    if said(r"\b(?:make|making|giv\w+|coin) change\b|\bchange (?:for|of) (?:a )?(?:\d|dollar|quarter)|\b(?:make|pay|making|paying)\b.*\b(?:cents?|dollar|pence)\b"):
        amount = 100 if said(r"\b(?:a|1) dollar\b") else said.of(r"cents?|pence|change for|change of|make|pay") or said.only()
        return filled("change", n=amount)
    if said(r"\b(?:set|sets) partitions?\b|\b(?:split|divid|sort)\w* (?:\w+ )?(?:up )?into (?:groups|teams)\b|\bpartitions? (?:of )?(?:a |the )?sets?\b|\bbell (?:numbers?|triangle)\b|\bst[ei]rling\b") or said(rf"\b(?:split|divide|partition|group|put|sort|ways)\w*\b.*\b\d+ (?:different |distinct )?{THINGS}\b.*\b(?:into|in)\b.*\b(?:groups?|teams?|blocks?|subsets?|piles?|parts?)\b"):
        if said(r"\bst[ei]rling\b") and len(said.numbers()) == 2:
            n, k = said.numbers()
        else:
            k = said.of(r"groups?|teams|blocks?|piles?|parts?|subsets?")
            rest = Said(re.sub(r"\b\d+ (?:groups?|teams|blocks?|piles?|parts?|subsets?)\b", " ", said.s))
            n = rest.of(THINGS + "|bell numbers?|stirling numbers?") or rest.only()
        return filled("groups", n=n, k=k)
    if said(r"\b(?:integer|number) partitions?\b|\bpartitions? of (?:the )?(?:numbers? |integers? )?(?:\d|a number|an integer)|\byoung (?:diagrams?|tableau\w*)\b|\bferrers\b|\bways to (?:write|add up to|sum to|split) (?:the number )?\d+(?: as a sum)?\b"):
        kind = "distinct" if said(r"\b(?:distinct|different|unequal)\b") else "odd" if said(r"\bodd\b") else None
        return filled("partitions", n=said.only() or (said.numbers() or [None])[0], sort=kind)
    if said(r"\b(?:arrang\w+|re-?arrang\w+|letters|anagrams?) (?:of|in) (?:a|the|any) word\b(?! \w)"):
        return filled("letters")
    if m := said(r"\b(?:letters?|anagrams?|word|spell\w*)\b.*?\b(?:in|of|from|word|spell)\b (?:the )?(?:word )?[\"'“]?([a-z]{2,})[\"'”]? *$"):
        if said(r"\b(?:arrang\w+|re-?arrang\w+|anagrams?|permut\w+|order\w*|ways|letters? (?:in|of))\b") and not re.fullmatch(THINGS + "|words?|alphabet|them|it", m[1]):
            return filled("letters", word=m[1])
    if said(r"\banagrams?\b|\b(?:arrang\w+|permut\w+)\b.*\b(?:repeated|identical) (?:letters?|items?|things?)\b|\bmultinomials?\b|\bmultiset permutations?\b"):
        return filled("letters")
    if found := read_tree(said):
        return found
    return read_selection(said)


def read_tree(said: Said):
    """ "tree diagram of 3 coin flips", "3 shirts, 2 trousers and 2 hats"."""
    if not said(r"\btree diagrams?\b|\bcounting trees?\b|\b(?:probability|possibility|outcome) trees?\b|\bmultiplication (?:principle|rule)\b|\bcounting principle\b|\brule of product\b|\boutfits?\b|\bproduct rule for counting\b|\bmenu combinations\b"):
        return None
    if m := said(r"\b(?:(\d+) )?(?:coins?|(?:coin )?(?:flips?|tosses))\b"):
        return filled("tree", stages=(2,) * int(m[1] or 3), names=("flip",) * int(m[1] or 3))
    if m := said(r"\b(?:(\d+) )?(?:dice|die)\b"):
        return filled("tree", stages=(6,) * int(m[1] or 2), names=("roll",) * int(m[1] or 2))
    listed = [(int(n), name) for n, name in re.findall(r"\b(\d+) ([a-z]+)\b", said.s) if name not in ("stages", "steps", "and", "by", "x", "choices", "options", "outfits")]
    if not listed:
        numbers = [int(v) for v in re.findall(r"\d+", said.s)]
        return filled("tree", stages=tuple(numbers) or None, names=("",) * len(numbers) or None)
    return filled("tree", stages=tuple(n for n, _ in listed), names=tuple(name for _, name in listed))


REPEAT = r"\b(?:with|allowing|allow|can|may|including) (?:any )?(?:repeat\w*|repetitions?|replacement|duplicates?|be repeated)\b|\brepeats? (?:are |is )?(?:allowed|ok|okay|fine)\b|\brepetitions? (?:are |is )?allowed\b|\bcan repeat\b"
NO_REPEAT = r"\b(?:without|no|not? allow\w*) (?:any )?(?:repeat\w*|repetitions?|replacement|duplicates?)\b|\brepeats? (?:are |is )?not allowed\b"


def read_selection(said: Said):
    """Permutations, combinations, factorials, subsets, codes."""
    repeat = "yes" if said(REPEAT) and not said(NO_REPEAT) else "no"
    if m := said(r"\b(?:(\d+)[- ]?(?:digit|number) (?:pins?|codes?|passwords?|pass ?codes?|combination locks?|locks?)|(?:pins?|passwords?|pass ?codes?|codes?) (?:with|of) (\d+) digits)\b"):
        return filled("choose", n=10, r=int(m[1] or m[2]), order="yes", repeat="no" if said(NO_REPEAT) else "yes", names="digits")
    if said(r"\bbinary (?:strings?|words?|sequences?|numbers?|codes?)\b") or said(r"\bpower ?-?sets?\b") or said(r"\bsubsets?\b"):
        size = said(r"\b(\d+)[- ]?element subsets?\b") or said(r"\bsubsets? (?:of|with) (?:size )?(\d+)(?: elements?)? (?:of|from|in|out of)\b") or said(r"\bsize (\d+)\b")
        if size:
            rest = Said(said.s[:size.start()] + " , " + said.s[size.end():])
            return filled("choose", n=rest.of(THINGS) or rest.only(), r=int(size[1]), order="no", repeat="no")
        return filled("subsets", n=said.of(THINGS + r"|length|bits?|digits?|long") or said.only())
    if said(r"\blotter(?:y|ies)\b|\blotto\b"):
        found = sorted(said.numbers())
        return filled("choose", n=found[1] if len(found) == 2 else 49, r=found[0] if len(found) == 2 else 6, order="no", repeat="no")
    if m := said(r"\b(\d+) ?(?:choose|c|taken) ?(\d+)\b") or said(r"\bc ?\( ?(\d+) ?, ?(\d+) ?\)"):
        return filled("choose", n=int(m[1]), r=int(m[2]), order="no", repeat=repeat)
    if m := said(r"\b(\d+) ?(?:permute|p|pick) ?(\d+)\b") or said(r"\bp ?\( ?(\d+) ?, ?(\d+) ?\)"):
        return filled("choose", n=int(m[1]), r=int(m[2]), order="yes", repeat=repeat)
    if said(r"\bn ?(?:choose|c) ?[kr]\b|\bbinomial coefficients?\b"):
        return filled("choose", order="no", repeat=repeat)
    if said(r"\bn ?p ?[kr]\b"):
        return filled("choose", order="yes", repeat=repeat)
    if m := said(r"\b(\d+) ?factorial\b|\bfactorial (?:of )?(\d+)\b"):
        n = int(m[1] or m[2])
        return filled("choose", n=n, r=n, order="yes", repeat="no")
    if said(r"\bfactorials?\b"):
        return filled("choose", n=4, r=4, order="yes", repeat="no")
    combining = said(r"(?<!linear )\bcombinations?\b(?! of (?:the )?(?:vectors?|functions?|u\b|i-hat))|\bcommittees?\b") or \
        said(rf"\b(?:choos\w+|pick\w*|select\w*)\b.*\b\d+ (?:\w+ )?(?:from|of|out of|among)\b.*\b\d+\b") or said(r"\bways\b.*\b(?:choose|pick|select)\b.*\d") or said(r"\border (?:doesn't|does not|not) matter\b.*\d")
    arranging = said(r"\bpermutations?\b") or said(rf"\b(?:arrang\w+|order\w*|line up|lin\w+ up|seat\w*|sit|rank\w*|shuffl\w+)\b.*\b\d+ (?:different |distinct )?{THINGS}\b") or said(r"\bways\b.*\b(?:arrange|order|line up|seat|sit|stand|finish)\b") or said(r"\border matters\b.*\d")
    if combining and said(r"\bmatri|\bvectors?\b|\bx\b"):
        combining = None
    if (combining or arranging) and (m := said(r"\b(abcd?e?f?g?)\b")) and m[1] == "abcdefg"[:len(m[1])]:
        said = Said(said.s.replace(m[1], f"{len(m[1])} letters"))
    if combining or arranging:
        order = "yes" if arranging and not (said(r"\bcombinations?\b") and not said(r"\bpermutations?\b")) else "no"
        found = said.numbers()
        n = r = None
        if m := said(rf"\b(\d+)(?: \w+)? (?:from|out of|of|among|chosen from|picked from)(?: \w+)*? (\d+)\b"):
            r, n = int(m[1]), int(m[2])
        elif m := said(rf"\bof (\d+)(?: \w+)?,? (?:taken|choos\w+|pick\w*|in groups of|at a time|taking|by) ?(\d+)\b"):
            n, r = int(m[1]), int(m[2])
        elif len(found) == 2:
            n, r = max(found), min(found)
        elif len(found) == 1:
            n = found[0]
            r = n if order == "yes" else None
            if said(rf"\b(?:committees?|groups?|teams?|choos\w+|pick\w*|select\w*)\b(?: of)? \d+(?: \w+)?\s*$"):
                n, r = None, n
        return filled("choose", n=n, r=r, order=order, repeat=repeat)
    if said(r"\bcombinatorics?\b|\bcombinatorial\b|\bcounting (?:problems?|methods?|techniques?|principles?)\b") or said(r"^ (?:(?:show me|some|do|a) )*counting $"):
        return "counting", {}
    return None


def listing(items) -> list:
    """All of them if there's room, or else enough of the start to see how they go."""
    out = list(islice(items, MOST + 1))
    return out if len(out) <= MOST else out[:SOME]


def ceiling(a: int, b: int) -> int:
    return ceil(a / b)
