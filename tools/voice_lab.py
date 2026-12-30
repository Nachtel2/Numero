"""Compare speech models on the same recordings, judged by what ends up on screen.

    .venv/bin/python tools/voice_lab.py record recordings              # read the phrases aloud, once
    .venv/bin/python tools/voice_lab.py compare recordings small.en base.en distil-small.en
    .venv/bin/python tools/voice_lab.py compare recordings small.en,beam_size=5 my_module:MyModel

A model is a Whisper model's name, a transcriber's name, or "module:Class",
with any settings after commas. "Same picture" counts the recordings that lead
to exactly what typing the phrase does.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path.cwd())]

from mathaide.__main__ import load_settings  # noqa: E402
from mathaide.voice import DETECTORS, TRANSCRIBERS, Cutter, Microphone, make  # noqa: E402
from mathaide.voice.audio import load, save  # noqa: E402
from mathaide.voice.spoken import is_request, tidy  # noqa: E402


def phrases():
    lines = (ROOT / "tools" / "voice_phrases.txt").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(line for line in lines if line.strip() and not line.startswith("#")):
        before, _, said = line.rpartition(" > ")
        yield f"{number:03d}", before, said


def sentence(source, detector, cutter):
    """The next whole sentence from a source."""
    detector.reset()
    cutter.reset()
    for frame in source.frames(lambda: True):
        event = cutter.feed(frame, detector.hear(frame))
        if event == "end":
            return cutter.audio
        if event == "drop":
            cutter.reset()


def record(folder: Path, settings: dict):
    folder.mkdir(parents=True, exist_ok=True)
    detector, cutter = make(DETECTORS, settings["detector"], settings), Cutter(**settings.get("pauses", {}))
    print("Read each line aloud. Ctrl+C stops; run it again to carry on where you left off.")
    for name, _, said in phrases():
        if not (folder / f"{name}.wav").exists():
            print(f"\n  {said}", flush=True)
            save(folder / f"{name}.wav", sentence(Microphone(settings["microphone"] or None), detector, cutter))
    print("\nAll recorded.")


def picture(stage, before, request, spoken=False):
    stage.clear()
    stage.setup()
    for r, aloud in ((before, False), (request, spoken)):
        if r:
            stage.submit(r, aloud)
            for _ in range(40):
                stage.update_mobjects(1 / 30)
    stage.update_frame(force_draw=True)
    return np.asarray(stage.get_image().convert("L"), int), stage.message


def transcriber(described: str, settings: dict):
    name, *options = described.split(",")
    options = {key: json.loads(value) if value[:1] in "0123456789\"tf" else value for key, value in (o.split("=", 1) for o in options)}
    if ":" in name:
        section, own = name.replace(":", "."), {}
    elif name in TRANSCRIBERS:
        section, own = name, {}
    else:
        section, own = settings["transcriber"], {"model": name}
        name = section
    return make(TRANSCRIBERS, name, settings | {section: settings.get(section, {}) | own | options})


def compare(folder: Path, models: list[str], settings: dict, quiet: bool):
    from mathaide.stage import Stage
    stage = Stage(camera_config=dict(resolution=(480, 270)))
    stage.debug = False
    wanted, clips = {}, []
    for name, before, said in phrases():
        found = sorted(folder.glob(f"{name}*.wav"))
        if found:
            wanted[name] = picture(stage, before, tidy(said))
            if wanted[name][1]:
                print(f"even typed, {said!r} gives: {wanted[name][1]}")
        clips += [(f, name, before, said, load(f)) for f in found]
    if not clips:
        sys.exit(f"No recordings in {folder}. Make some with: voice_lab.py record {folder}")
    seen, table = {}, []
    for model in models:
        began = time.perf_counter()
        engine = transcriber(model, settings)
        engine.transcribe(np.zeros(16_000, np.float32))
        loading, times, right = time.perf_counter() - began, [], 0
        print(f"\n{model}")
        for file, name, before, said, audio in clips:
            began = time.perf_counter()
            heard = engine.transcribe(audio)
            times.append(time.perf_counter() - began)
            request = tidy(heard)
            if (name, request) not in seen:
                got = picture(stage, before, request if is_request(request) else "", True)
                seen[name, request] = np.abs(got[0] - wanted[name][0]).max() < 8
            right += seen[name, request]
            if not seen[name, request] and not quiet:
                print(f"  {file.name}: {said!r} was heard as {heard!r}" + (f" -> {request!r}" if request != heard.lower().strip(' .') else ""))
        table.append((model, right, 1e3 * np.median(times), 1e3 * np.percentile(times, 95), loading))
    print(f"\n{'model':44s} same picture   usual ms   slow ms   loading s")
    for model, right, usual, slow, loading in table:
        print(f"{model:44s} {right:5d}/{len(clips):<6d} {usual:9.0f} {slow:9.0f} {loading:11.1f}")


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("what", choices=["record", "compare"])
    args.add_argument("folder", type=Path)
    args.add_argument("models", nargs="*", default=["small.en"])
    args.add_argument("--quiet", action="store_true", help="only the totals")
    args = args.parse_args()
    settings = load_settings()["voice"]
    if args.what == "record":
        try:
            record(args.folder, settings)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        compare(args.folder, args.models, settings, args.quiet)


if __name__ == "__main__":
    main()
