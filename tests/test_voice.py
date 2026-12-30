"""Listening, from sound to a request, without a microphone."""
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mathaide.__main__ import load_settings
from mathaide.stage import KEY_F2, Stage
from mathaide.voice import DETECTORS, TRANSCRIBERS, Cutter, make
from mathaide.voice.audio import FRAME, RATE, Recording, load, save
from mathaide.voice.codeword import after_codeword
from mathaide.voice.listener import Listener
from mathaide.voice.spoken import is_request, tidy

CLIPS = Path(__file__).parent / "clips"


def quiet(seconds):
    return np.random.default_rng(0).normal(0, 0.001, int(seconds * RATE)).astype(np.float32)


# ---- Finding sentences ------------------------------------------------------

def events(pattern, **settings):
    """Feed a Cutter "speech, silence, speech..." lengths in frames, starting with silence."""
    cutter, out = Cutter(**settings), []
    for i, length in enumerate(pattern):
        for _ in range(length):
            event = cutter.feed(np.full(FRAME, i % 2, np.float32), float(i % 2))
            if event:
                out.append(event)
            if event in ("end", "drop"):
                out.append(len(cutter.heard)) if event == "end" else None
                cutter.reset()
    return out


def test_a_sentence_ends_after_a_long_enough_pause():
    assert events([20, 30, 40])[:3] == ["start", "pause", "end"]
    assert events([20, 30, 12, 30, 40])[:5] == ["start", "pause", "resume", "pause", "end"]  # a breath in the middle
    assert events([20, 30, 4, 30, 40])[:3] == ["start", "pause", "end"]  # too short to be even that


def test_the_first_sound_is_kept_and_clicks_are_dropped():
    assert events([50, 30, 40])[3] == 12 + 30 + 22  # lead-in, speech, and the pause itself
    assert events([20, 2, 60]) == ["start", "drop"]


def test_a_very_long_sentence_is_cut():
    assert "end" in events([5, 700], longest=10)


# ---- Words ------------------------------------------------------------------

@pytest.mark.parametrize("heard, meant", [
    ("Show me a forie. Her series.", "show me a fourier series"), ("Fourier, or series", "fourier series"), ("Tailor series of sine x.", "taylor series of sine x"),
    ("Miemann sum of x squared", "riemann sum of x squared"), ("Show me the secret line.", "show me the secant line"), ("the Taurus.", "a torus"),
    ("at a square.", "add a square"), ("To circles.", "two circles"), ("Rotate at 45 degrees.", "rotate it by 45 degrees"), ("Double jay hat.", "double j-hat"),
    ("Set the second entry of a Vida 5.", "set the second entry of av to 5"), ("Rotate 90 degrees about the index axis.", "rotate 90 degrees about the x axis"),
    ("ln x at 2°6", "ln x at 2 degree 6"), ("Limit of 1 over x is x goes to infinity.", "limit of 1 over x as x goes to infinity"),
    ("Use fifty rectangles.", "use 50 rectangles"), ("forty-five degrees", "45 degrees"), ("one hundred and twenty degrees", "120 degrees"),
    ("make it three D", "make it 3d"), ("sum of x2 on a 2x2", "sum of x^2 on a 2x2"), ("set it to two point five", "set it to 2.5"), ("by one and a half", "by 1.5"),
    ("move the point one to the left", "move the point one to the left"), ("double all three dimensions of Av", "double all three dimensions of av"),
    ("and a square", "and a square"), ("Um, so, a circle.", "a circle"),
    ("add another sec.", "add another set"), ("remove the last sec", "remove the last set"), ("at 5.", "at 5"), ("had 5", "add 5"), ("had x squared", "add x squared"), ("ed birds", "add birds"), ("got another stage", "add another stage"),
    ("save this as less than one", "save this as lesson one"), ("shade less than one", "shade less than one"), ("reopen the close tab", "reopen the closed tab"), ("at x equals 2", "at x equals 2"), ("make the left one bigger", "make the left one bigger")])
def test_tidying(heard, meant):
    assert tidy(heard) == meant


@pytest.mark.parametrize("said", [
    "a circle inside a square", "double the height", "can you show me a derivative", "what does a derivative look like", "taylor series", "x equals 5",
    "v sub z equals four", "and a triangle", "rotate it", "50 rectangles", "the cross product", "i-hat to (2, 1)", "what's bigger, a circle or a square", "undo"])
def test_requests_are_let_through(said):
    assert is_request(tidy(said))


@pytest.mark.parametrize("said", [
    "So the derivative is the slope of this line.", "And as you can see the area gets smaller.", "This is what we call a vector.",
    "Remember that a circle has infinitely many points.", "The sum of the angles in a triangle is 180.", "Does anyone know what a matrix is?",
    "So if we take the limit we get two.", "The circle and the square have the same area.", "Thank you.", ""])
def test_explaining_is_not_asking(said):
    assert not is_request(tidy(said))


# ---- The whole chain, with stand-ins ----------------------------------------

class Loud:
    """A detector for tests: anything loud is speech."""

    def __init__(self, level=0.01):
        self.level = level

    def reset(self):
        pass

    def hear(self, frame):
        return float(np.abs(frame).max() > self.level)


class Scripted:
    """A transcriber for tests: says the next line whatever it hears."""

    def __init__(self, lines=(), slow=0.0):
        self.lines, self.slow, self.heard = list(lines), slow, 0

    def transcribe(self, audio):
        if not audio.any():
            return ""
        time.sleep(self.slow)
        self.heard += 1
        return self.lines.pop(0)


class Screen:
    def __init__(self):
        self.asked, self.states = [], []

    def submit(self, request, spoken=False):
        self.asked.append(request)

    def hearing(self, state, words=None):
        self.states.append((state, words))


def listen(sound, transcriber, **settings):
    """Run a listener over a recording, start to finish."""
    screen = Screen()
    listener = Listener(Recording(sound), Loud, lambda: transcriber, Cutter(), screen, **settings)
    listener.detector, listener.transcriber = Loud(), transcriber
    threading.Thread(target=listener.work, daemon=True).start()
    listener.hear()
    until(lambda: listener.sentences.empty())
    time.sleep(0.05 + 2 * getattr(transcriber, "slow", 0))
    return listener, screen


def until(true, seconds=5):
    end = time.time() + seconds
    while not true() and time.time() < end:
        time.sleep(0.005)
    assert true()


def speech(seconds=0.8):
    return 0.3 * np.sin(np.arange(int(seconds * RATE)) / 5).astype(np.float32)


@pytest.mark.parametrize("slow", [0.0, 0.15])
def test_each_sentence_becomes_one_request(slow):
    sound = np.concatenate([quiet(0.5), speech(), quiet(1), speech(), quiet(1)])
    _, screen = listen(sound, Scripted(["Show me a circle.", "Double the radius."], slow))
    assert screen.asked == ["show me a circle", "double the radius"]


def test_a_breath_does_not_split_a_sentence():
    sound = np.concatenate([quiet(0.5), speech(), quiet(0.4), speech(), quiet(1)])
    for slow in (0.0, 0.1):
        words = Scripted(["a circle", "a circle inside a square", "a circle inside a square"], slow)
        _, screen = listen(sound, words)
        assert len(screen.asked) == 1  # what was made of the first half is thrown away


def said(*lines, gaps=1.0, codeword="Numero"):
    """What reaches the stage, and what is shown, when these are said one after another."""
    gaps = gaps if isinstance(gaps, tuple) else (gaps,) * len(lines)
    sound = np.concatenate([quiet(0.5)] + [part for gap in gaps for part in (speech(), quiet(gap))])
    return listen(sound, Scripted(lines), codeword=codeword)[1]


def test_nothing_happens_without_the_codeword():
    lines = ["Show me a square.", "Double the radius.", "Now draw a line here.", "Stop listening.", "Undo."]
    screen = said(*lines)
    assert screen.asked == [] and not any(words for _, words in screen.states) and "muted" not in dict(screen.states)
    assert said(*lines[:2], codeword="").asked == ["show me a square", "double the radius"]  # as before, if it's turned off


@pytest.mark.parametrize("lines, asked", [
    (["Numero, show me a circle.", "Show me a square."], ["show me a circle"]),  # each request needs it
    (["Okay, now look at this. Numero, plot x squared."], ["plot x squared"]),
    (["Hey Numero, add a square."], ["add a square"]), (["Numero undo"], ["undo"]),
    (["Numero, tailor series of sine x."], ["taylor series of sine x"]),
    (["Numero.", "Show me a circle.", "Show me a square."], ["show me a circle"]),  # a pause after it
    (["Numero, show me", "a circle"], ["show me a circle"]),
    (["Numero.", "The area is what we want.", "Show me a circle."], ["show me a circle"]),
    (["I made this picture with Numero because it is quick."], []), (["The numerator is x.", "Show me the numerator."], []),
])
def test_only_what_follows_the_codeword_is_a_request(lines, asked):
    assert said(*lines).asked == asked


def test_it_stops_waiting_after_a_while():
    screen = said("Numero.", "Show me a circle.", gaps=(12.0, 1.0))
    assert screen.asked == [] and ("called", None) in screen.states and screen.states[-1][0] == "listening"


def test_the_codeword_can_mute():
    assert said("Numero, stop listening.").states[-1][0] == "muted"


@pytest.mark.parametrize("heard, request_", [
    ("Numo, show me a circle.", "show me a circle"), ("Pneumo double the radius.", "double the radius"), ("New mero, undo.", "undo"),
    ("New Merrow, undo.", "undo"), ("Heinu mero add a square.", "add a square"), ("Okay, look at that. Numo, show me a histogram.", "show me a histogram"),
    ("Pneumero.", ""), ("numeros, undo", "undo"),
])
def test_misspelled_codewords(heard, request_):
    assert after_codeword(heard, "Numero")[1] == request_


@pytest.mark.parametrize("heard", [
    "The numerator is x squared.", "Numerator times two.", "Numerous ways to show this.", "Numbers add up to ten.", "Number five, show me that.", "Numeral systems.",
    "Numerical methods, draw a line.", "No more than three.", "New area is twice as large.", "In Roman numerals, that's ten.", "Show me a circle.", "Now move it.", "Humor me.", ""])
def test_other_words_are_not_the_codeword(heard):
    assert after_codeword(heard, "Numero") is None
    assert after_codeword("Compute the area.", "Computer") is None and after_codeword("Computer, undo", "computer")[1] == "undo"


def test_muting_closes_the_microphone():
    listener, screen = listen(np.concatenate([speech(), quiet(1)]), Scripted(["Stop listening."]))
    assert not listener.wanted.is_set() and screen.asked == [] and screen.states[-1][0] == "muted"

    class Endless:
        open = False

        def frames(self, wanted):
            self.open = True
            while wanted():
                time.sleep(0.001)
                yield quiet(FRAME / RATE)
            self.open = False
    source = Endless()
    listener = Listener(source, Loud, Scripted, Cutter(), Screen())
    listener.start()
    until(lambda: source.open)
    listener.toggle()
    until(lambda: not source.open)
    listener.toggle()
    until(lambda: source.open)
    listener.toggle()


def test_trouble_is_shown_and_harmless():
    def missing():
        raise RuntimeError("no such model")
    screen = Screen()
    Listener(Recording(quiet(1)), Loud, missing, Cutter(), screen).start()
    until(lambda: screen.states[-1:] == [("broken", "voice is off: no such model")])


# ---- Choosing engines -------------------------------------------------------

def test_engines_are_chosen_by_name_with_their_own_settings():
    loud = make(DETECTORS, "tests.test_voice:Loud", {"tests.test_voice.Loud": {"level": 0.5}})
    assert loud.level == 0.5
    with pytest.raises(ValueError, match="silero"):
        make(DETECTORS, "nothing", {})
    settings = load_settings()["voice"]
    assert settings["detector"] in DETECTORS and settings["transcriber"] in TRANSCRIBERS
    Cutter(**settings["pauses"])


# ---- The stage --------------------------------------------------------------

@pytest.fixture(scope="module")
def stage():
    stage = Stage(camera_config=dict(resolution=(320, 180)))
    stage.debug = False
    return stage


def test_speech_that_means_nothing_leaves_no_message(stage):
    stage.setup()
    stage.submit("a circle", spoken=True)
    stage.submit("let me drink some water", spoken=True)
    stage.update_mobjects(1 / 60)
    assert stage.visual.shape.name == "circle" and not stage.message
    stage.submit("make it 40 zogs", spoken=False)
    stage.update_mobjects(1 / 60)
    assert stage.message
    stage.submit("a circle with radius 3 inside a square with side 4", spoken=True)
    stage.update_mobjects(1 / 60)
    assert "fit" in stage.message  # understood but impossible: worth saying


def test_what_was_heard_is_shown_and_f2_mutes(stage):
    stage.setup()
    presses = []
    stage.listener = type("L", (), {"toggle": lambda self: presses.append(1)})()
    stage.on_key_press(KEY_F2, 0)
    stage.listener = None
    assert presses == [1]
    for state in ("starting", "listening", "called", "hearing", "thinking", "muted", "broken"):
        stage.hearing(state, "it costs $5 " * 30)
        stage.update_mobjects(1 / 60)
        points = stage.voice_words.get_points()
        assert len(points) and points[:, 0].min() > 0 and points[:, 0].max() < 7.1


# ---- The real models, on synthesised speech ---------------------------------

@pytest.fixture(scope="module")
def engines():
    settings = load_settings()["voice"]
    try:
        return make(DETECTORS, "silero", settings), make(TRANSCRIBERS, "faster-whisper", settings)
    except Exception as problem:
        pytest.skip(f"the speech models aren't here: {problem}")


@pytest.mark.parametrize("clip, said", [("taylor", "taylor series"), ("circle_in_square", "a circle inside a square"), ("taller", "make the cylinder taller")])
def test_real_speech(engines, clip, said):
    detector, transcriber = engines
    screen = Screen()
    listener = Listener(Recording(np.concatenate([quiet(1), load(CLIPS / f"{clip}.wav"), quiet(1.5)])), None, None, Cutter(), screen)
    listener.detector, listener.transcriber = detector, transcriber
    threading.Thread(target=listener.work, daemon=True).start()
    listener.hear()
    until(lambda: screen.asked, 20)
    assert len(screen.asked) == 1 and said in screen.asked[0]


def test_noise_is_not_speech(engines):
    noise = np.random.default_rng(1).normal(0, 0.05, 4 * RATE).astype(np.float32)
    hum = 0.1 * np.sin(2 * np.pi * 50 * np.arange(4 * RATE) / RATE).astype(np.float32)
    for sound in (noise, hum, quiet(4)):
        cutter = Cutter()
        engines[0].reset()
        assert not [e for f in Recording(sound).frames(lambda: True) if (e := cutter.feed(f, engines[0].hear(f))) == "end"]
    assert not is_request(tidy(engines[1].transcribe(noise)))


def test_saving_and_loading(tmp_path):
    save(tmp_path / "a.wav", speech())
    assert np.allclose(load(tmp_path / "a.wav"), speech(), atol=1e-4)


@pytest.mark.parametrize("heard, meant", [
    ("Standard deviation between x to the endpoints.", "standard deviation between x to the n points"), ("standard deviation of x-squared points", "standard deviation of x squared points"),
    ("Set into 3.", "set n to 3"), ("flip it 5,000 times", "flip it 5000 times"), ("flip it five thousand times", "flip it 5000 times"), ("Pi chart.", "pie chart"), ("bays theorem", "bayes theorem"),
    ("vectors 1, 200 and 3, 100", "vectors 1, 200 and 3, 100"),
])
def test_statistics_as_heard(heard, meant):
    assert tidy(heard) == meant


@pytest.mark.parametrize("said, asked", [
    ("the mean of 3 and 5", True), ("mean median and mode", True), ("roll two dice", True), ("sort them", True), ("the mean is the balance point", False),
    ("so the mean of this data is five", False), ("the median isn't affected by outliers", False), ("the standard deviation tells you the spread", False),
])
def test_statistics_asked_for_or_talked_about(said, asked):
    assert is_request(tidy(said)) == asked
