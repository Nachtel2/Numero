"""Is someone speaking? One answer per 32 ms frame.

To try another detector, write a class with these two methods and either add it
to DETECTORS or name it in settings.toml as "module:Class". Its settings come
from the section of the same name and arrive as keyword arguments.
"""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Protocol

import numpy as np

from mathaide.voice.audio import RATE


class Detector(Protocol):
    def hear(self, frame: np.ndarray) -> float:
        """How likely it is, from 0 to 1, that this frame is speech."""

    def reset(self):
        """Forget what came before; the next frame isn't a continuation."""


class Silero:
    """Silero VAD's ONNX model, run directly so that PyTorch isn't needed."""
    context = 64  # samples of the last frame the model wants to see again

    def __init__(self):
        import onnxruntime
        folder = Path(find_spec("silero_vad").submodule_search_locations[0])  # found, not imported: that needs PyTorch
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.model = onnxruntime.InferenceSession(str(folder / "data" / "silero_vad.onnx"), options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.before = np.zeros(self.context, np.float32)

    def hear(self, frame):
        sound = np.concatenate([self.before, frame])[None]
        chance, self.state = self.model.run(None, {"input": sound, "state": self.state, "sr": np.array(RATE)})
        self.before = frame[-self.context:]
        return float(chance[0, 0])


DETECTORS = {"silero": Silero}
