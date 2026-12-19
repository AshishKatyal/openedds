"""Command line.

    openedds list                    list the talktorials
    openedds start [folder]          copy all talktorials into a folder (default: openedds_talktorials) and open Jupyter
    openedds start [folder] --no-jupyter
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__

HERE = Path(__file__).parent / "talktorials"


def talktorials() -> list[tuple[str, str, Path]]:
    out = []
    for d in sorted(p for p in HERE.iterdir() if p.is_dir() and p.name.startswith("T") and not p.name.startswith("T000")):
        nb = d / "talktorial.ipynb"
        if not nb.exists():
            continue
        first = json.loads(nb.read_text(encoding="utf-8"))["cells"][0]["source"]
        first = "".join(first) if isinstance(first, list) else first
        title = first.splitlines()[0].lstrip("# ").split("·", 1)[-1].strip()
        out.append((d.name.split("_", 1)[0], title, d))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="openedds", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"openedds {__version__}")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("list", help="list the talktorials")
    s = sub.add_parser("start", help="copy the talktorials into a folder and open Jupyter")
    s.add_argument("folder", nargs="?", default="openedds_talktorials")
    s.add_argument("--no-jupyter", action="store_true")
    args = p.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    if args.command in (None, "list"):
        for tid, title, _ in talktorials():
            print(f"{tid}  {title}")
        return 0
    dest = Path(args.folder)
    dest.mkdir(parents=True, exist_ok=True)
    for tid, _, d in talktorials() + [("T000", "template", HERE / "T000_template")]:
        target = dest / d.name
        if target.exists():
            print(f"{target} exists, kept as it is")
            continue
        shutil.copytree(d, target)
    print(f"Talktorials copied to {dest.resolve()}")
    if args.no_jupyter:
        return 0
    if shutil.which("jupyter") is None:
        print("Jupyter is not installed: pip install jupyterlab, or open the notebooks in VS Code or Google Colab.")
        return 0
    return subprocess.call(["jupyter", "lab", str(dest)])


if __name__ == "__main__":
    sys.exit(main())
