"""Listening: from a microphone to requests the stage understands.

    microphone -> detector (is this speech?) -> Cutter (where does the sentence
    start and end?) -> transcriber (what was said?) -> codeword (was it said to
    us?) -> spoken.tidy (maths words that get misheard) -> stage.submit

The detector and the transcriber are the parts to experiment with. Both are
chosen by name in settings.toml; see detect.py and transcribe.py for adding one.
"""
from __future__ import annotations

from mathaide.voice.audio import Microphone
from mathaide.voice.cutter import Cutter
from mathaide.voice.detect import DETECTORS
from mathaide.voice.engines import make
from mathaide.voice.listener import Listener
from mathaide.voice.transcribe import TRANSCRIBERS


def listener_for(settings: dict, stage) -> Listener:
    """A listener set up as settings.toml's [voice] section says, not yet started."""
    return Listener(
        source=Microphone(settings.get("microphone") or None),
        make_detector=lambda: make(DETECTORS, settings["detector"], settings),
        make_transcriber=lambda: make(TRANSCRIBERS, settings["transcriber"], settings),
        cutter=Cutter(**settings.get("pauses", {})),
        stage=stage,
        codeword=settings.get("codeword", ""),
    )
