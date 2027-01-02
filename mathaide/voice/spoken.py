"""Between any transcriber and the stage: fix maths words that get misheard, and
tell a request from someone simply talking."""
from __future__ import annotations

import re

# Only changes that make sense where they're matched, since other words are said too.
MISHEARD = [
    (r"(\d)\s*°\s*(\d)", r"\1 degree \2"),  # "at two, degree six" -> "at 2°6"
    (r"\b(?:tailor|tyler|taylor's|tayler)(?= (?:series|polynomials?|expansions?|approximations?)\b)", "taylor"),
    (r"\b(?:taylor|tailor|tyler) (?:ser[iy]es|serious|theories)\b", "taylor series"),
    (r"\b(?:fo+r+(?:e|ie|y|ia|ier|iay|yay)?|for you|four[ -]?(?:year?|ier?|a)|fourier)[,.]? ?(?:(?:or|her|are|a|year) )?(?:series|theories|serious)\b", "fourier series"),
    (r"\b(?:[mrw]iemann?|re+man+|rayman|raymond|remand?|reimann?|lehman) (sums?|integrals?)\b", r"riemann \1"),
    (r"\b(?:seak\w+|seeking|secret|sequin|second|seconds|sec and|seek and) line\b", "secant line"),
    (r"\bcos[yi]nx\b", "cosine x"), (r"\bco-?sign\b", "cosine"), (r"\bcos[yi]ne?s?\b", "cosine"),
    (r"\bsign (?=(?:of )?\(?\d*x\b)", "sine "),
    (r"\b(?:eigen|igan|i can|icon|eye gun|agen)[ -]?(vectors?|values?)\b", r"eigen\1"),
    (r"\beye (?=(?:pi|pie|x|t|z|theta|squared|cubed|times|plus|minus|over|sine?|cosine)\b)", "i "), (r"\b(plus|minus|times|over|to the(?: power of)?|pi|(?:multiply|multiplied) by) eye\b", r"\1 i"), (r"\b(e|to the i|\d|two|times i|times) pie\b", r"\1 pi"),
    (r"\b(?:oiler|oilers|oyler|boiler|uler|yuler|euler|eulers)(?:'?s)? (?=(?:formula|identity|number|constant|equation)\b)", "euler's "),
    (r"\b(i|j|k|eye|jay|kay)[ -]?hats?\b", lambda m: {"eye": "i", "jay": "j", "kay": "k"}.get(m[1], m[1]) + "-hat"),
    (r"\ba ?v(?:ida|ita|eda)\b", "av to"), (r"\ba v\b", "av"),
    (r"\b(?:the |a |at |uh )?(?:taurus|tourus|tour us|tore us)\b", "a torus"),
    (r"\b(?:rhom?bus|rom bus)\b", "rhombus"), (r"\bpair of bola\b", "parabola"),
    (r"\b([xy])([23])\b", r"\1^\2"),  # "x2" for x squared
    (r"\b(dot|cross)-product\b", r"\1 product"),
    (r"\babout the (?:index|ex|eggs) axis\b", "about the x axis"), (r"\b([xyz])-axis\b", r"\1 axis"),
    (r"^(?:at|had|and at|ad) (?=(?:an?|another|the)\b)", "add "),
    (r"^((?:show me|give me|draw) )?(?:to|too) (?=\w+s\b)", lambda m: (m[1] or "") + "two "),
    (r"\b(\w) is \1 (?=goes|approaches|tends|gets)", r"\1 as \1 "), (r"\bdegrees celsius\b", "degrees"),
    (r"\brotate at (?=\d|an?\b)", "rotate it by "),
    (r"^(show me|give me|draw)[,.] ", r"\1 "),
    (r"\bpi (?=charts?\b|graphs?\b)", "pie "), (r"\bbar (?:grass|graft|craft|gras)\b", "bar graph"), (r"\b(?:history|histo|hist a) ?-?grams?\b", "histogram"),
    (r"\b(?:box|bucks|fox|boxed) (?:plot|plots|blot|plod)\b", "box plot"), (r"\bscatter ?(?:plot|blot|plots)\b", "scatter plot"), (r"\bstandard (?:deviations?|division|deviate|derivation)\b", "standard deviation"),
    (r"\b(?:kai|chai|ky|kye|high|chi|pi|pie)[ -]?squared? (?=distribution|test)", "chi squared "), (r"\b(?:poison|person|poisson's|possum|pois+ons?) distribution\b", "poisson distribution"),
    (r"\b(?:by|bi|buy|buying,?)[ -]?(?:nomial|no meal|gnomial|nominal)\b", "binomial"), (r"\b(?:bays|bay|base|bayes|bayes'|bay's|baze|bayes's) (?:theorem|theorum|rule|theory)\b", "bayes theorem"),
    (r"\b(?:pea|pee)[ -]?value\b", "p value"), (r"\b(?:tea|tee)[ -]?(test|distribution)\b", r"t \1"), (r"\b(a|1|one|the|another) dye\b", r"\1 die"), (r"\b(?:media|medium)(?= (?:of|and mode)\b)", "median"),
    (r"\bx to the (?:end ?-?points?|nth points?|end points?|in points)\b", "x to the n points"), (r"\b([xy])-(squared|cubed)\b", r"\1 \2"), (r"^(set|make|change) (?:into|in to|end to|and to) (?=\w+$)", r"\1 n to "),
    (r"\bhigh ?-?(?:light|lite|lights)\b|\bhi-?lights?\b", "highlight"), (r"\b(?:circum ?-?fer[ae]nces?|sir comference|circumf[a-z]*rence)\b", "circumference"), (r"^(?:(?:a |the )?racer|and eraser|erasure|(?:a )?razor)$", "eraser"),
    (r"\bhypot ?news\b|\bhigh pot(?:e|a)? ?nuse\b", "hypotenuse"), (r"^martha (?=max|min|root|zero|vert|peak)", "mark the "), (r"^used (?=the .*(?:marker|pen|eraser)$)", "use "),
    (r"\bpointed x\b", "point at x"), (r"^(?:had|add) appointed\b", "add a point at"), (r"\bboundary,? (?:hit|had) x\b", "boundary at x"),
    (r"\b(?:mandel|mandle|mendel|mantle|man del|mandal|mandela?)[ -]?(?:brot|bro|broad|brought|bra|brat|bread|braut|bot|brott)t?'?s?(?: set)?\b", "mandelbrot set"), (r"\b(?:julia|julie|giulia|julian|julia's) (?:set|sets|said)\b", "julia set"),
    (r"\b(?:ven|van|vin|then|vent|wen|when|bend|fen|zen|vend) (?=diagrams?\b)", "venn "), (r"\bcard(?:io|ia|i)(?:id|oid|d|ed|yd)s?\b", "cardioid"), (r"\b(?:mobius|moebius|mo[bv]ius|mobeus|moby(?:us|ous)|möbius) strip\b", "mobius strip"),
    (r"\b(?:kline|cline|klein|clean|climb|claimed|kleine) bottle\b", "klein bottle"), (r"\b(?:lisa|lissa|liss?a|liza)[ -]?(?:jous?|zhu|ju|joe|jew|sue|jews|jou)\b", "lissajous"), (r"\b(?:tree ?foil|tre foil|trefoil|tray foil) (?:knot|not|nut)\b", "trefoil knot"),
    (r"\bjul\w*,? (?:a |is |his |ha)?set\b", "julia set"), (r"\bcardio(?:lid| would| it)\b", "cardioid"), (r"\b(?:tandem|tannian|tension|tangents?) plane\b", "tangent plane"), (r"^ahelix\b", "a helix"),
    (r"\btr[ie]f\w* (?:not|knot|nut)\b", "trefoil knot"), (r"\bslope (?:feels?|filled|fields?)\b", "slope field"), (r"\bnumber (?:lying|lion|lines|lyin)\b", "number line"), (r"\bl[aeiy]ss?[aeiou]\w*(?= (?:curves?|figures?)\b)", "lissajous"),
    (r"\b([xyz]) square(?=$| [a-z]*(?:plus|minus)\b)", r"\1 squared"), (r"^of (?=[xy]\b)", ""), (r"^((?:shade|highlight|colou?r) only),? (?:yay|hey|ay|eh|gay|day)$", r"\1 a"), (r"^union b\b", "a union b"), (r"^analytic curve$", "elliptic curve"),
    (r"\bpolar rows\b", "polar rose"), (r"\b(?:victor|vector|factor) (?=fields?\b)", "vector "), (r"\b(?:contra|counter|contour|con tour) (?=maps?\b|plots?\b|lines?\b)", "contour "), (r"\bpiece ?(?:wise|ways|wife|wives)\b", "piecewise"),
    (r"\b(?:para metric|parametrics?|perimetric|barometric|pair of metric) (?=curves?|equations?)", "parametric "), (r"\b(?:boundry|boundries|bound rees)\b", "boundaries"),
    (r"^(?:jade|shape|shaved?|shades) (?=between|above|below|within|the)", "shade "), (r"\b(?:buying,? )?no meal distribution\b", "binomial distribution"), (r"\bquartel(s?)\b|\bquarter aisle(s?)\b", lambda m: "quartile" + (m[1] or m[2] or "")),
    (r"\b(?:pas[ck]o'?s?|pascal'?s?|paschal'?s?|rascal'?s?|pasqual'?s?|haskell'?s?) triangles?\b", "pascal's triangle"), (r"\bho(?:key|ki|kie|ckie|cky|ckey) stick\b", "hockey stick"),
    (r"^(?:(?:bine?|bion|by|buy),? )?(?:no ?meal|nom[ie]+al|noemiel|gnomial|nominal) (?:theorem|theorum|serum|expansion)\b", "binomial theorem"),
    (r"\bpass(?:es)? (?=(?:on|across|through) an? .*grid\b)", "paths "), (r"^(?:a|ate) queens?$", "8 queens"), (r"\b(?:vintage or|in teacher|interior|inter jer) partitions?\b", "integer partitions"),
    (r"\b(?:the arrangements|deranged ?ments?|the rangements|de-?rangements?)$", "derangements"), (r"\b(?:tower|towers|power) of (?:hanoy|annoy|hanoi|han oi|a noise?|hannoy|hannah)\b", "tower of hanoi"),
    (r"\b(?:catalina|catalan|catalonia|catalog|cattle in|cat alan) numbers\b", "catalan numbers"), (r"\bpigeon[ -]hole\b", "pigeonhole"), (r"\bsterling numbers\b", "stirling numbers"), (r"\b(\d+), (choose|factorial)\b", r"\1 \2"),
    (r"^(?:at|had|ed) (?=(?:an?|\d+|two|three|four) (?:bar|star|divider)s?\b)", "add "),
    (r"^(?:at|had|got|ed|and at) (?=(?:another|(?:one|two|three|\d+) more)\b)", "add "), (r"^ed (?=[a-z]{3,}s$)", "add "), (r"^(?:at|had) (?=[a-z] (?:squared|cubed|to the)\b|(?:co)?sine?\b)", "add "), (r"^had (?=-?\d)", "add "),
    (r"^(add|remove|delete)((?: (?:a|an|another|one|two|three|\d+|more|the|last|first|second|third|fourth|fifth|new))+) sec(s?)\b", r"\1\2 set\3"), (r"^((?:save|open|load)\b.*?) (?:less than|lessen|less in|listen) (?=one|two|three|four|five|six|seven|eight|nine|ten|\d)", r"\1 lesson "),
    (r"\b(?:hop ?-?fields?|hopfields|hot field|half ?field|hopped field|hop feel(?:ed|d)?|hopfeld|hope field|hop filled) (?=net|work)", "hopfield "), (r"\b(hopfield|neural|recurrent|convolutional|feed ?forward) net works?\b", r"\1 network"), (r"\b(?:neuro|nero|neuron|normal|natural|noodle|nural|neuro-) (?=networks?\b|nets?\b)", "neural "),
    (r"\bmulti[ -]?(?:layer|lair|later|player)(?:ed)?,? (?:perceptrons?|perceptions?|percep tron|perceptor|percepter|preceptron|perception on)\b", "multi-layer perceptron"), (r"\b(?:a |the )?(?:percep(?:tron|trons)|percep tron|preceptron|perceptor|percepter|per ?sep ?tron)\b", "perceptron"), (r"^(show me (?:a|the)|a|draw a) perception$", r"\1 perceptron"),
    (r"\b(?:r\.? ?n\.? ?n\.?|r and n|are and n|are n n|r n ns|ar and en|our n n)(?=$|[ ,.])", "rnn"), (r"\b(?:l\.? ?s\.? ?t\.? ?m\.?|ls tm|l s team|lst m|ellis tm|lstn|lsdm)(?=$|[ ,.])", "lstm"), (r"\b(?:m\.? ?l\.? ?p\.?|ml p|m lp|emma lp)(?=$|[ ,.])", "mlp"),
    (r"\bgradient (?:decent|dissent|descends?|de ?sent|ascent of|the scent|to sent|descendant)\b", "gradient descent"), (r"\b(?:k|kay|cay|okay|came|cake|chi|key)[ ,-]*(?:means?|beans|mains|meme|memes|maine)(?= (?:clustering|with|on)\b|$)", "k-means"), (r"\bk-?means? (?:clustering|classering|cluster in|cluster ring)\b", "k-means clustering"),
    (r"\b(?:ray ?lou|rayloo|ray loo|reloo|relu|re lu|reyloo|railu|really|ray lu|ray-lu|rel u|relo)(?= (?:function|activation)\b|$)", "relu"), (r"\b(?:sig ?moyd|sigmoyd|sigma oid|sigmund|sig moid|signoid|sick moid|sigmoids)\b", "sigmoid"), (r"\bback[ -]?prop(?:ag|og|er)\w* ?(?:gation|ation)?\b", "backpropagation"), (r"\b(?:x|ex|eggs) ?-?(?:or|ore|oar)(?= (?:gate|problem|function|data|perceptron)\b)", "xor"),
    (r"\b(new|next|another|previous|last|first|second|third|this|the) (?:tap|tabs|tam)$", r"\1 tab"), (r"^(?:re-?open|bring back) the close tab$", "reopen the closed tab"),
]


UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                    "fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)} | {"fourty": 40}
SMALL = "|".join(list(UNITS)[1:10])


def digits(s: str) -> str:
    """Some models write "forty five", others "45". Lone small numbers are left as
    words: the stage reads those, and "one" isn't always a number."""
    s = re.sub(rf"\b({'|'.join(TENS)})(?:[ -]({SMALL}))?\b", lambda m: str(TENS[m[1]] + UNITS.get(m[2], 0)), s)
    s = re.sub(rf"\b(a|\d+|{SMALL}) hundred(?: (?:and )?(\d+|{'|'.join(UNITS)}))?\b",
               lambda m: str(100 * int(UNITS.get(m[1], 1 if m[1] == "a" else m[1])) + (int(UNITS.get(m[2], m[2])) if m[2] else 0)), s)
    s = re.sub(rf"\b(a|\d+|{SMALL}) thousand\b", lambda m: str(1000 * int(UNITS.get(m[1], 1 if m[1] == "a" else m[1]))), s)
    s = re.sub(r"(?<![\d,])(\d{1,3}),(\d{3})\b(?!,)", r"\1\2", s)  # "5,000"; a list has spaces after its commas
    number = rf"\d+|{'|'.join(UNITS)}"
    s = re.sub(rf"(?<!\bthe )(?<!\bthis )(?<!\bthat )\b(?:({number}) )?point((?: ?(?:{SMALL}|zero|oh|\d+))+)\b",
               lambda m: f"{UNITS.get(m[1], m[1] or 0)}." + "".join(str(UNITS.get(w, 0 if w == "oh" else w)) for w in m[2].split()), s)
    s = re.sub(r"\b(\d+(?:\.\d+)?|one|two|three) and (?:a|one) half\b", lambda m: str(float(UNITS.get(m[1], m[1])) + 0.5), s)
    return re.sub(r"\b(two|three|2|3)[ -]?(?:d|dee)\b", lambda m: {"two": "2", "three": "3"}.get(m[1], m[1]) + "d", s)


def tidy(heard: str) -> str:
    """What was most likely meant, in the plain form a typed request has."""
    s = re.sub(r"\s+", " ", heard.lower()).strip(" .,?!…\"“”-")
    s = re.sub(r"^(?:(?:um+|uh+|so|okay|ok|alright|all right|well)[,.]? )+(?=\S)", "", s)
    for pattern, meant in MISHEARD:
        s = re.sub(pattern, meant, s)
    s = digits(s)
    return re.sub(r"\s+", " ", s).strip()


ASKING = r"""^(?:please |then |now |and |also |just |next |maybe |actually |sorry |no )*(?:
    show|draw|plot|graph|give|make|do|put|add|remove|delete|take|get|drop|hide|use|set|change|turn|move|shift|slide|push|pull|rotate|spin|tilt|flip|
    reflect|scale|stretch|shrink|grow|enlarge|expand|double|triple|halve|quarter|square|cube|increase|decrease|raise|lower|reduce|multiply|divide|subtract|
    swap|switch|replace|reverse|negate|invert|transpose|undo|redo|reset|restart|start|go|come|zoom|pan|center|centre|look|view|display|create|build|
    generate|visuali[sz]e|illustrate|demonstrate|animate|play|approximate|differentiate|integrate|find|compute|calculate|expand|try|let|bring|keep|
    highlight|unhighlight|emphasi[sz]e|colou?r|mark|label|focus|concentrate|erase|clear|wipe|trace|paint|draw|
    roll|toss|throw|sort|order|shade|sample|shuffle|repeat|draw|
    inscribe|circumscribe|fit|compare|separate|apply|point|align|clear|include|insert|convert|morph|transform|extend|widen|narrow|lift|drag|round|
    more|less|fewer|bigger|smaller|larger|taller|shorter|wider|closer|further|farther|another|same|again|back|
    can|could|would|will|i'd|i\ want|i\ would|i\ need|we\ need|let's|lets|what|what's|how|how's|help)\b"""
TALKING = r"""\b(?:is|are|was|were|isn't|aren't|means?|meant|we|we're|we've|they|they're|you|you're|you'll|he|she|because|since|therefore|think|know|remember|
    has|have|had|gives|gets|looks|equals|called|tells|says|said|which|why|who|there's|that's|it's|here's|this\ is|i|i'm|i've|i'll|does|did|don't|doesn't)\b"""


# Names that would otherwise sound like talking: "the mean of 3 and 5", "sample means".
QUIET = r"\b(?:plus|minus|times|over|to the(?: power of)?|pi|\d+|one|two|three|four|five|six|seven|eight|nine|ten) i\b(?! (?:want|think|mean|would|need|have|can|was|am|said|say|know|like))|[+*/^(-] ?i\b|\bi (?:x|t|z|pi|theta|squared|cubed|times|over|plus|minus)\b|"
QUIET += r"\bk-means\b|\b[ijk]-hat\b|^(?:the )?(?:sample )?means?(?=,| of\b| and\b| median\b|$)|\bsample means\b|\bmean (?=-?\d)|\bthe (?:sample |population )?mean\b"


def is_request(s: str) -> bool:
    """Whether a tidied sentence asks for something, rather than explaining it.

    "a circle inside a square" and "double the height" do; "the derivative is
    the slope of this line" doesn't.
    """
    if re.match(r"(?:f(?: of |\()z\b|(?:-?\d+ is )?[xy] is (?:greater|less|bigger|smaller|more|between|at (?:least|most))\b)", s) or re.search(ASKING, s, re.X) or re.match(rf"[\w' -]{{1,24}} (?:equals?|is equal to) (?:-|minus |negative )?(?:\d|{'|'.join(UNITS)})", s):
        return True
    return bool(s) and not re.search(TALKING, re.sub(QUIET, " ", s), re.X) and len(s.split()) <= 18
