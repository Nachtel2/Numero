"""Freeze the current code as one runnable file in playground/.

    python tools/build_playground.py 02-linear-algebra

The file holds its own copy of the code, so later changes can't affect it. It
uses this project's .venv, found from where the file is, which keeps it small;
so it has to stay in playground/. On Windows, run the .cmd file beside it.
"""
import io
import shutil
import sys
import tempfile
import zipapp
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MAIN = """\
import sys
sys.argv.insert(1, "--debug")  # typed requests stand in for voice
from mathaide.__main__ import main
main()
"""
# Linux and macOS read this first line by line; Python skips it and runs the zip after it.
SHELL = b"""#!/bin/sh
exec "$(dirname "$0")/../.venv/bin/python" "$0" "$@"
"""
WINDOWS = '@"%~dp0..\\.venv\\Scripts\\python.exe" "%~dp0{name}" %*\r\n@if errorlevel 1 pause\r\n'


def build(name: str, folder: Path = ROOT / "playground") -> Path:
    target = folder / name
    if target.exists():
        sys.exit(f"{target} already exists; pick a new name so older milestones stay as they were.")
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ROOT / "mathaide", Path(tmp) / "mathaide", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "settings.toml", Path(tmp) / "mathaide" / "settings.toml")
        (Path(tmp) / "__main__.py").write_text(MAIN, encoding="utf-8")
        packed = io.BytesIO()
        zipapp.create_archive(tmp, packed, compressed=True)
    target.write_bytes(SHELL + packed.getvalue())
    target.chmod(0o755)
    (folder / f"{name}.cmd").write_bytes(WINDOWS.format(name=name).encode())
    return target


if __name__ == "__main__":
    print(build(sys.argv[1]))
