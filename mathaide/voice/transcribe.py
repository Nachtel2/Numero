"""What was said? One sentence of sound in, its words out.

To try another model:
  - any Whisper model faster-whisper can load: change `model` in settings.toml
    ("base.en", "distil-small.en", "large-v3-turbo", or a folder);
  - anything else: write a class with a `transcribe` method, and either add it to
    TRANSCRIBERS or name it in settings.toml as "module:Class". Its settings come
    from the section of the same name and arrive as keyword arguments.

tools/voice_lab.py compares them on the same recordings.
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np

from mathaide.voice.audio import RATE

# Words worth expecting, for models that can be given a hint.
HINT = ("Taylor series of sine x, Fourier series, Riemann sum, secant line, eigenvectors of a 3x3 matrix, "
        "double j-hat, add a square, two circles, a torus, bar graph, standard deviation, binomial, "
        "cardioid, Lissajous curve, trefoil knot, a helix, Mobius strip, Julia set, slope field, tangent plane, A union B.")


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> str:
        """The words in 16 kHz mono float32 sound, or "" if there are none.

        It may also have `expect(codeword)`, called once, if knowing the
        codeword helps it to spell it.
        """


class FasterWhisper:
    """Any Whisper model, run by faster-whisper."""

    def __init__(self, model="small.en", device="auto", compute_type="default", threads=6, beam_size=1, hint=HINT, window=12.0):
        from faster_whisper import WhisperModel

        class Whisper(WhisperModel):
            """Whisper always reads 30 s, nearly all silence here. Reading less is much
            faster; but well under 10 s it starts repeating itself."""
            frames = 3000

            def encode(self, features):
                return super().encode(np.ascontiguousarray(features[..., :self.frames]))

        options = dict(device=device, compute_type=compute_type, cpu_threads=threads)
        try:
            self.model = Whisper(model, local_files_only=True, **options)  # no need to go online once it's downloaded
        except Exception:
            self.model = Whisper(model, **options)
        self.window = window
        self.options = dict(beam_size=beam_size, initial_prompt=hint or None, language="en",
                            temperature=0.0, condition_on_previous_text=False, without_timestamps=True)

    def expect(self, codeword):
        """With the codeword in the hint, Whisper gets it right twice as often."""
        self.options["initial_prompt"] = f"{codeword}, {self.options['initial_prompt'] or 'show me a circle.'}"

    def transcribe(self, audio):
        seconds = len(audio) / RATE
        parts = self._read(audio, max(self.window, seconds + 2))
        if any(p.compression_ratio > 2.4 for p in parts):  # it's repeating itself
            parts = self._read(audio, 30)
        said = " ".join(p.text.strip() for p in parts if p.no_speech_prob < 0.6 or p.avg_logprob > -1.0).strip()
        # What Whisper tends to come up with for a cough or a chair.
        return "" if re.fullmatch(r"\W*(you|bye|thank you( (so|very) much)?|thanks( for watching)?|okay|oh|hmm*|uh|um)?\W*", said, re.I) else said

    def _read(self, audio, window):
        self.model.frames = min(3000, round(100 * window))
        most = 20 + round(8 * len(audio) / RATE)  # nobody speaks faster than this many tokens
        return list(self.model.transcribe(audio, max_new_tokens=most, **self.options)[0])


TRANSCRIBERS = {"faster-whisper": FasterWhisper}
