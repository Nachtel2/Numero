"""Run the visual aide:  python -m mathaide ["taylor series of sin x"]"""
from __future__ import annotations

import argparse
import logging
import tomllib
from importlib.resources import files
from pathlib import Path

from mathaide.system import SYSTEM, for_this_system, plain_output


def load_settings() -> dict:
    packed = files("mathaide") / "settings.toml"  # present in playground builds
    path = packed if packed.is_file() else Path(__file__).resolve().parent.parent / "settings.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def main():
    args = argparse.ArgumentParser(prog="mathaide", description="A live visual aide for teaching maths.")
    args.add_argument("request", nargs="*", help="what to show first, in plain English")
    args.add_argument("--monitor", help="open on this monitor (a name, or 1, 2...) instead of the one in settings.toml")
    args.add_argument("--snapshot", metavar="FILE", help="save a picture off-screen instead of opening a window")
    args.add_argument("--debug", action="store_true", help="show a text box that stands in for voice input")
    args.add_argument("--no-voice", action="store_true", help="don't listen")
    args.add_argument("--microphone", help="part of the name of the one to use")
    args.add_argument("--transcriber", help="use this one instead of the one in settings.toml")
    args.add_argument("--model", help="the speech model to use, e.g. base.en")
    args = args.parse_args()
    plain_output()
    logging.basicConfig(level=logging.WARNING)
    if args.debug:
        logging.getLogger("mathaide").setLevel(logging.INFO)

    from mathaide.stage import Stage, StageWindow
    if args.snapshot:
        snapshot(args.request, args.snapshot, args.debug)
        return

    settings = load_settings()
    if SYSTEM == "macos":
        print("Numero doesn't work properly on macOS yet: the picture can get garbled, or it can crash.", flush=True)
    window = StageWindow(args.monitor or for_this_system(settings["monitor"]), settings["window_size"])

    voice = settings["voice"]
    voice["microphone"] = args.microphone or voice["microphone"]
    voice["transcriber"] = args.transcriber or voice["transcriber"]
    if args.model:
        voice.setdefault(voice["transcriber"], {})["model"] = args.model

    class Lesson(Stage):
        debug = args.debug
        folder = Path(settings["saves"]).expanduser() if settings.get("saves") else None

        def construct(self):
            if voice["enabled"] and not args.no_voice:
                from mathaide.voice import listener_for
                self.listener = listener_for(voice, self)
                self.listener.start()
            if args.request:
                self.submit(" ".join(args.request))

    Lesson(window=window).run()


def snapshot(requests: list[str], path: str, debug: bool = False):
    """Apply each request in turn, let the animation settle, and save the result."""
    from mathaide.stage import Stage
    stage = Stage(camera_config=dict(resolution=(1920, 1080)))
    stage.debug = debug
    stage.setup()
    for request in requests:
        stage.submit(request)
        for _ in range(120):
            stage.update_mobjects(1 / 60)
    stage.update_frame(force_draw=True)
    stage.get_image().convert("RGB").save(path)
    if stage.message:
        print(stage.message)


if __name__ == "__main__":
    main()
