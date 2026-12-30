"""Runs the whole chain in the background, so the picture never waits for it."""
from __future__ import annotations

import logging
import queue
import re
import threading

import numpy as np

from mathaide.voice.spoken import is_request, tidy

log = logging.getLogger(__name__)

STARTING, LISTENING, HEARING, THINKING, MUTED, BROKEN = "starting", "listening", "hearing", "thinking", "muted", "broken"


class Sentence:
    """One stretch of speech, on its way to becoming words."""

    def __init__(self, audio: np.ndarray):
        self.audio = audio
        self.finished = False   # the speaker did stop there
        self.unwanted = False   # they carried on, so this was only part of it
        self.words: str | None = None


class Listener:
    def __init__(self, source, make_detector, make_transcriber, cutter, stage, wake_word=""):
        self.source, self.make_detector, self.make_transcriber = source, make_detector, make_transcriber
        self.cutter, self.stage, self.wake_word = cutter, stage, wake_word.lower().strip()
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
        for frame in self.source.frames(self.wanted.is_set):
            self.follow(self.cutter.feed(frame, self.detector.hear(frame)))
        self.give_up()

    def follow(self, event: str | None):
        if event == "start":
            self.stage.hearing(HEARING)
        elif event == "pause":  # perhaps they're done: get going on it
            self.current = Sentence(self.cutter.audio)
            self.sentences.put(self.current)
        elif event == "resume":
            self.give_up()
        elif event == "drop":
            self.cutter.reset()
            self.stage.hearing(LISTENING)
        elif event == "end":
            if self.current is None:
                self.current = Sentence(self.cutter.audio)
                self.sentences.put(self.current)
            with self.lock:
                self.current.finished = True
                ready = self.current.words is not None
            if ready:
                self.deliver(self.current.words)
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
            self.deliver(words)

    def deliver(self, words: str):
        said = tidy(words)
        log.info("heard %r -> %r", words, said)
        if re.fullmatch(r"(?:please )?(?:stop listening|mute(?: yourself)?)", said):
            self.toggle()
            return
        self.stage.hearing(LISTENING, words)
        if self.wake_word:
            called = re.search(rf"\b{re.escape(self.wake_word)}\b[,.!]?\s*(.+)", said)
            if called:
                self.stage.submit(tidy(called[1]), spoken=True)
        elif is_request(said):
            self.stage.submit(said, spoken=True)
