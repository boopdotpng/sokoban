"""Generate physics-only rooms. No solver, demonstrations or puzzle files."""
import random
from pathlib import Path

from soko.rules import write_levels

ROOT = Path(__file__).resolve().parents[1]


def rooms(rng, count, seen):
    # Grow connected floor. Curriculum rooms have exactly 32 floor tiles.
    while count:
        floor = {rng.randrange(1, 9) * 10 + rng.randrange(1, 9)}
        edge = set()
        cell = next(iter(floor))
        size = rng.randint(33, 52)
        while len(floor) < size:
            edge.update(i for i in (cell-10, cell+10, cell-1, cell+1)
                        if 1 <= i // 10 <= 8 and 1 <= i % 10 <= 8 and i not in floor)
            cell = rng.choice(sorted(edge))
            edge.remove(cell)
            floor.add(cell)
        layout = frozenset(floor)
        if layout in seen:
            continue
        seen.add(layout)
        cells = ["#"] * 100
        for i in floor:
            cells[i] = " "
        n = rng.randint(1, 4)
        for i, token in zip(rng.sample(sorted(floor), 2*n+1), "@" + "$"*n + "."*n):
            cells[i] = token
        yield str(count), ["".join(cells[i:i+10]) for i in range(0, 100, 10)]
        count -= 1


if __name__ == "__main__":
    dest = ROOT / "data/pretrain"
    dest.mkdir(parents=True, exist_ok=True)
    rng = random.Random(8401)
    seen = set()
    for split, count in (("train", 65000), ("valid", 1000)):
        write_levels(dest / f"{split}.txt", rooms(rng, count, seen))
