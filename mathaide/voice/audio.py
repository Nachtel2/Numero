"""Where sound comes from. Everything downstream gets 16 kHz mono float32 frames."""
from __future__ import annotations

import queue
import wave
from typing import Iterator

import numpy as np

RATE = 16_000
FRAME = 512  # samples: 32 ms, the size Silero needs


def find_device(name: str | None, devices, usual: int = 0) -> int | None:
    """The number of the first microphone whose name contains `name`; None for the system's choice.

    Windows lists each one several times, once per sound system. The `usual` one
    comes first: it converts any microphone's sound to the rate we need.
    """
    if not name:
        return None
    found = [(d["hostapi"] != usual, i) for i, d in enumerate(devices) if name.lower() in d["name"].lower() and d["max_input_channels"] > 0]
    if not found:
        raise RuntimeError(f"no microphone is called {name!r}; `python -m sounddevice` lists them")
    return min(found)[1]


class Microphone:
    """The system's chosen microphone, or the first whose name contains `name`."""

    def __init__(self, name: str | None = None):
        self.name = name

    def frames(self, wanted) -> Iterator[np.ndarray]:
        """Frames for as long as wanted() is true. The microphone is closed afterwards."""
        import sounddevice as sd
        waiting: queue.Queue[np.ndarray] = queue.Queue()
        with sd.InputStream(samplerate=RATE, blocksize=FRAME, channels=1, dtype="float32", device=find_device(self.name, sd.query_devices(), sd.default.hostapi),
                            callback=lambda data, *_: waiting.put(data[:, 0].copy())) as stream:
            while wanted():
                try:
                    yield waiting.get(timeout=0.5)
                except queue.Empty:
                    if not stream.active:
                        raise RuntimeError("the microphone stopped")


class Recording:
    """Sound that already exists, for tests and comparing models."""

    def __init__(self, audio: np.ndarray):
        self.audio = audio

    def frames(self, wanted) -> Iterator[np.ndarray]:
        for start in range(0, len(self.audio) - FRAME + 1, FRAME):
            if not wanted():
                return
            yield self.audio[start:start + FRAME]


def load(path) -> np.ndarray:
    with wave.open(str(path)) as file:
        if (file.getframerate(), file.getnchannels(), file.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path} should be 16 kHz, mono, 16 bit")
        return np.frombuffer(file.readframes(file.getnframes()), np.int16).astype(np.float32) / 32768


def save(path, audio: np.ndarray):
    with wave.open(str(path), "wb") as file:
        file.setframerate(RATE)
        file.setnchannels(1)
        file.setsampwidth(2)
        file.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
