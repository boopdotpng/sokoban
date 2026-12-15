"""Audit physics train/validation against puzzle sets before pretraining."""
from pathlib import Path

from soko.rules import read_levels

root = Path(__file__).resolve().parents[1] / "data"


def layout(rows):
    return bytes(c == "#" for row in rows for c in row)


physics = set()
for split, expected in (("train", 65000), ("valid", 1000)):
    levels = read_levels(root / "pretrain" / f"{split}.txt")
    assert len(levels) == expected
    for _, rows in levels:
        walls = layout(rows)
        assert walls not in physics and 33 <= walls.count(0) <= 52
        physics.add(walls)
print(f"{len(physics):,} distinct pretraining layouts including validation")

for n in (1, 2, 3):
    levels = read_levels(root / "generated" / f"boxes{n}.txt")
    unique = set()
    for _, rows in levels:
        assert layout(rows) not in physics
        assert tuple(rows) not in unique
        unique.add(tuple(rows))
    print(f"{len(unique):,} distinct {n}-box puzzles, zero shared layouts")

# Optional full benchmark audit. An identical room can have different object placements.
if (root / "boxoban-levels").exists():
    boards = {tuple(rows) for split in ("train", "valid")
              for _, rows in read_levels(root / "pretrain" / f"{split}.txt")}
    checked = 0
    for path in (root / "boxoban-levels").glob("**/[0-9][0-9][0-9].txt"):
        for _, rows in read_levels(path):
            assert tuple(rows) not in boards, path
            checked += 1
    print(f"{checked:,} Boxoban boards, zero exact matches")
