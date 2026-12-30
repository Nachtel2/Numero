"""Runs the whole chain in the background, so the picture never waits for it."""
from __future__ import annotations

import logging
import queue
import re
import threading

import numpy as np

from mathaide.voice.audio import FRAME, RATE
from mathaide.voice.codeword import after_codeword
from mathaide.voice.spoken import is_request, tidy

log = logging.getLogger(__name__)

STARTING, LISTENING, CALLED, HEARING, THINKING, MUTED, BROKEN = "starting", "listening", "called", "hearing", "thinking", "muted", "broken"
PATIENCE = 8.0  # seconds to start asking, after a pause that follows the codeword
UNFINISHED = r"(?:(?:can|could|would) you |please )*(?:show(?: me)?|give me|draw|plot|graph|make|add)?(?: (?:a|an|the))?"


class Sentence:
    """One stretch of speech, on its way to becoming words."""

    def __init__(self, audio: np.ndarray, began: float):
        self.audio = audio
        self.began = self.ended = began  # in seconds of listening
        self.finished = False   # the speaker did stop there
        self.unwanted = False   # they carried on, so this was only part of it
        self.words: str | None = None


class Listener:
    def __init__(self, source, make_detector, make_transcriber, cutter, stage, codeword=""):
        self.source, self.make_detector, self.make_transcriber = source, make_detector, make_transcriber
        self.cutter, self.stage, self.codeword = cutter, stage, codeword.strip()
        self.waiting: tuple[float, str] | None = None  # called, but not asked yet: until when, and how it began
        self.clock = self.began = 0.0
        self.sentences: queue.Queue[Sentence] = queue.Queue()
        self.lock = threading.Lock()
        self.wanted = threading.Event()
        self.wanted.set()
        self.current: Sentence | None = None

    def start(self):
        threading.Thread(target=self.guard, args=(self.listen,), name="listening", daemon=True).start()

    def guard(self, work):
        """The visuals must carry on, with typing or the mouse, whatever goes wrong here."""
        try:
            work()
        except Exception as problem:
            log.exception("Voice recognition stopped")
            self.stage.hearing(BROKEN, f"voice is off: {problem}")

    def toggle(self):
        """Mute or unmute. The microphone is really closed while muted."""
        if self.wanted.is_set():
            self.wanted.clear()
            self.stage.hearing(MUTED)
        else:
            self.wanted.set()
            self.stage.hearing(LISTENING)

    # -- Hearing: finds sentences --

    def listen(self):
        self.stage.hearing(STARTING)
        self.detector, self.transcriber = self.make_detector(), self.make_transcriber()
        if self.codeword and hasattr(self.transcriber, "expect"):
            self.transcriber.expect(self.codeword)
        self.transcriber.transcribe(np.zeros(16_000, np.float32))  # the first go is slow
        threading.Thread(target=self.guard, args=(self.work,), name="transcribing", daemon=True).start()
        while True:
            self.wanted.wait()
            self.stage.hearing(LISTENING)
            self.hear()

    def hear(self):
        """Listen until muted, or until a recording ends."""
        self.detector.reset()
        self.cutter.reset()
        self.waiting = None
        for frame in self.source.frames(self.wanted.is_set):
            self.clock += FRAME / RATE
            self.follow(self.cutter.feed(frame, self.detector.hear(frame)))
            self.lose_patience()
        self.give_up()

    def lose_patience(self):
        waiting = self.waiting
        if waiting and self.clock > waiting[0] and not self.cutter.heard and self.sentences.empty():
            self.waiting = None
            self.stage.hearing(LISTENING)

    def follow(self, event: str | None):
        if event == "start":
            self.began = self.clock
            self.stage.hearing(HEARING)
        elif event == "pause":  # perhaps they're done: get going on it
            self.current = Sentence(self.cutter.audio, self.began)
            self.sentences.put(self.current)
        elif event == "resume":
            self.give_up()
        elif event == "drop":
            self.cutter.reset()
            self.stage.hearing(CALLED if self.waiting else LISTENING)
        elif event == "end":
            if self.current is None:
                self.current = Sentence(self.cutter.audio, self.began)
                self.sentences.put(self.current)
            with self.lock:
                self.current.finished, self.current.ended = True, self.clock
                ready = self.current.words is not None
            if ready:
                self.deliver(self.current)
            else:
                self.stage.hearing(THINKING)
            self.current = None
            self.cutter.reset()

    def give_up(self):
        if self.current:
            self.current.unwanted = True
            self.current = None

    # -- Understanding: turns them into words --

    def work(self):
        while True:
            self.transcribe(self.sentences.get())

    def transcribe(self, sentence: Sentence):
        if sentence.unwanted:
            return
        words = self.transcriber.transcribe(sentence.audio)
        with self.lock:
            sentence.words = words
            ready = sentence.finished
        if ready:
            self.deliver(sentence)

    def deliver(self, sentence: Sentence):
        words, begun = sentence.words, ""
        if self.codeword:
            called = after_codeword(words, self.codeword)
            waiting, self.waiting = self.waiting, None
            if called:
                before, words = called
                if re.fullmatch(UNFINISHED, words.lower()):  # "Numero..." and then a pause: the rest is coming
                    self.waiting = sentence.ended + PATIENCE, words
                    self.stage.hearing(CALLED)
                    return
                if len(before.split()) > 3 and not is_request(tidy(words)):
                    words = ""  # speaking about it, not to it
            elif waiting and sentence.began <= waiting[0] and is_request(tidy(words)):
                begun = waiting[1] + " "
            else:
                if waiting and sentence.began <= waiting[0]:
                    self.waiting = waiting
                log.info("not for me: %r", words)
                self.stage.hearing(CALLED if self.waiting else LISTENING)
                return
        said = tidy(begun + words)
        log.info("heard %r -> %r", sentence.words, said)
        if re.fullmatch(r"(?:please )?(?:stop listening|mute(?: yourself)?)", said):
            self.toggle()
            return
        self.stage.hearing(LISTENING, words)
        if said and (self.codeword or is_request(said)):
            self.stage.submit(said, spoken=True)
