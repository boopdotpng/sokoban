"""Copy Boxoban sets from data/boxoban-levels into levels/ so the viewer lists them.

    git clone --depth 1 https://github.com/deepmind/boxoban-levels data/boxoban-levels
    python -m scripts.import_boxoban
"""
import glob
import os
import sys

from soko.rules import read_levels, write_levels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "boxoban-levels")
SETS = {  # viewer file -> source files
    "boxoban-hard": "hard/*.txt",
    "boxoban-medium": "medium/valid/000.txt",
    "boxoban-unfiltered": "unfiltered/test/000.txt",
}
for out, pattern in SETS.items():
    levels = []
    for path in sorted(glob.glob(os.path.join(SRC, pattern))):
        rel = os.path.relpath(path, SRC).removesuffix(".txt")
        levels += [(f"{rel}/{name}", rows) for name, rows in read_levels(path)]
    if not levels:
        sys.exit(f"nothing found at {SRC}/{pattern}; clone boxoban-levels first")
    write_levels(os.path.join(ROOT, "levels", f"{out}.txt"), levels)
    print(f"levels/{out}.txt: {len(levels)} levels")
