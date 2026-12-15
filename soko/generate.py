"""Level generator: a random room, then reverse play (pulling boxes off their
goals), so every level is solvable by construction. Same idea as DeepMind's
Boxoban generator. Stdlib only.
"""

import random

from soko.rules import DIRS, Level


def generate(rng: random.Random, h: int = 10, w: int = 10, n_boxes: int = 3,
             floor_frac: float = 0.45, reverse_steps: int = 1500, tries: int = 300) -> list[str]:
    """Random room + reverse play (pulling boxes off the goals), so every level
    is solvable by construction. Same idea as DeepMind's Boxoban generator."""
    for _ in range(tries):
        rows = _try_generate(rng, h, w, n_boxes, floor_frac, reverse_steps)
        if rows is not None:
            return rows
    raise RuntimeError("generator failed; try more floor or fewer boxes")


def _try_generate(rng, h, w, n_boxes, floor_frac, reverse_steps):
    # 1. carve a room with a random walk that likes to keep going straight
    interior = (h - 2) * (w - 2)
    floor = set()
    r, c = rng.randrange(1, h - 1), rng.randrange(1, w - 1)
    d = rng.randrange(4)
    while len(floor) < floor_frac * interior:
        floor.add(r * w + c)
        if rng.random() < 0.35:
            d = rng.randrange(4)
        dr, dc = DIRS[d]
        if 1 <= r + dr < h - 1 and 1 <= c + dc < w - 1:
            r, c = r + dr, c + dc
        else:
            d = rng.randrange(4)
    walls = frozenset(i for i in range(h * w) if i not in floor)
    cells = sorted(floor)
    if len(cells) < n_boxes + 4:
        return None

    # 2. boxes start on goals; player somewhere else
    goals = frozenset(rng.sample(cells, n_boxes))
    player = rng.choice([x for x in cells if x not in goals])
    lv = Level(h, w, walls, goals, goals, player)

    # 3. reverse play: walk randomly, sometimes pulling the box behind you
    box_of = {g: g for g in goals}  # current cell -> goal it started on
    best, best_score = None, 0
    for _ in range(reverse_steps):
        # half the time, if a box is next to us, walk away from it so it gets pulled
        pulls = [a for a in range(4) if lv.neighbor(player, a ^ 1) in box_of
                 and not lv.blocked(lv.neighbor(player, a)) and lv.neighbor(player, a) not in box_of]
        a = rng.choice(pulls) if pulls and rng.random() < 0.5 else rng.randrange(4)
        nxt = lv.neighbor(player, a)
        if lv.blocked(nxt) or nxt in box_of:
            continue
        behind = lv.neighbor(player, a ^ 1)
        if behind in box_of and rng.random() < 0.7:
            box_of[player] = box_of.pop(behind)
        player = nxt
        if any(b == g for b, g in box_of.items()):
            continue  # want every box off its goal
        score = sum(abs(b // w - g // w) + abs(b % w - g % w) for b, g in box_of.items())
        if score > best_score:
            best, best_score = (frozenset(box_of), player), score
    if best is None:
        return None
    boxes, player = best
    return Level(h, w, walls, goals, boxes, player).rows()
