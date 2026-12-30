"""Finds where each sentence starts and ends."""
from __future__ import annotations

from collections import deque

import numpy as np

from mathaide.voice.audio import FRAME, RATE


class Cutter:
    """Fed one frame at a time; says "start", "pause", "resume", "end" or "drop".

    A "pause" may turn out to be the end of the sentence, so the words so far are
    worth working out already. Times are in seconds.
    """

    def __init__(self, threshold=0.5, pause=0.25, end=0.7, shortest=0.2, longest=15.0, lead_in=0.4):
        def frames(seconds):
            return max(1, round(seconds * RATE / FRAME))
        self.threshold = threshold
        self.pause, self.end, self.shortest, self.longest = map(frames, (pause, end, shortest, longest))
        self.before: deque[np.ndarray] = deque(maxlen=frames(lead_in))  # so the first sound isn't cut off
        self.reset()

    def reset(self):
        self.before.clear()
        self.heard: list[np.ndarray] = []
        self.spoken = self.quiet = 0

    @property
    def audio(self) -> np.ndarray:
        return np.concatenate(self.heard)

    def feed(self, frame: np.ndarray, chance: float) -> str | None:
        if not self.heard:
            if chance < self.threshold:
                self.before.append(frame)
                return None
            self.heard = [*self.before, frame]
            self.spoken, self.quiet = 1, 0
            return "start"
        self.heard.append(frame)
        # Once someone is speaking, it takes a clearer silence to say they've stopped.
        if chance >= self.threshold - (0 if self.quiet else 0.15):
            paused = self.quiet >= self.pause
            self.spoken, self.quiet = self.spoken + 1, 0
            if len(self.heard) >= self.longest:
                return "end"
            return "resume" if paused else None
        self.quiet += 1
        if self.quiet == self.end:
            return "end" if self.spoken >= self.shortest else "drop"
        return "pause" if self.quiet == self.pause and self.spoken >= self.shortest else None
