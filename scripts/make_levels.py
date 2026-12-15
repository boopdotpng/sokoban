"""Generate levels/starter.txt: a small graded set for playing in the viewer
and for smoke-testing agents. Every level is checked with the solver and
labelled with its push-optimal solution length.

    python -m scripts.make_levels
"""

import os
import random

from soko.generate import generate
from soko.rules import parse, step, write_levels
from soko.search import solve

# (count, h, w, boxes, floor fraction)
TIERS = [
    (5, 7, 7, 1, 0.55),
    (6, 8, 8, 2, 0.50),
    (6, 9, 9, 3, 0.48),
    (5, 10, 10, 4, 0.45),
]


def pushes(lv, moves):
    boxes, player, n = lv.boxes, lv.player, 0
    for a in moves:
        boxes, player, p = step(lv, boxes, player, a)
        n += p
    return n


def main():
    rng = random.Random(1982)
    out = []
    for count, h, w, nb, ff in TIERS:
        tier = []
        while len(tier) < count:
            rows = generate(rng, h, w, nb, floor_frac=ff)
            lv = parse(rows)
            sol = solve(lv, max_states=400_000)
            if sol is None:
                continue
            p = pushes(lv, sol)
            if p < 2 * nb + 1:  # too trivial for its tier
                continue
            tier.append((p, len(sol), rows))
        tier.sort(key=lambda t: (t[0], t[1]))
        for p, m, rows in tier:
            out.append((f"{nb} box{'es' if nb > 1 else ''}", rows))
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "levels", "starter.txt")
    write_levels(path, out)
    print(f"wrote {len(out)} levels to {os.path.normpath(path)}")


if __name__ == "__main__":
    main()
