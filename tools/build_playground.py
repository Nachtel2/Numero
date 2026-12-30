"""Freeze the current code as one runnable file in playground/.

    .venv/bin/python tools/build_playground.py 02-linear-algebra

The file holds its own copy of the code, so later changes can't affect it. It
shares this project's .venv, which keeps it small; don't move or delete that.
"""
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


def build(name: str) -> Path:
    target = ROOT / "playground" / name
    if target.exists():
        sys.exit(f"{target} already exists; pick a new name so older milestones stay as they were.")
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ROOT / "mathaide", Path(tmp) / "mathaide", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "settings.toml", Path(tmp) / "mathaide" / "settings.toml")
        (Path(tmp) / "__main__.py").write_text(MAIN)
        zipapp.create_archive(tmp, target, interpreter=str(ROOT / ".venv/bin/python"), compressed=True)
    target.chmod(0o755)
    return target


if __name__ == "__main__":
    print(build(sys.argv[1]))
