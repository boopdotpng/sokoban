"""Write tests/vectors.jsonl: random levels + random action sequences with the
expected result of every step, from the reference implementation. Use it to
check the C++ simulator (see docs/SPEC.md, "Test vectors").

    python -m scripts.make_vectors [n]
"""

import json
import os
import random
import sys

from soko.generate import generate
from soko.rules import is_solved, parse, step
from soko.search import solve


def case(lv, rows, actions):
    boxes, player = lv.boxes, lv.player
    players, pushed, solved_at = [], [], None
    for t, a in enumerate(actions):
        boxes, player, p = step(lv, boxes, player, a)
        players.append(player)
        pushed.append(int(p))
        if solved_at is None and is_solved(lv, boxes):
            solved_at = t + 1
    return {
        "level": rows,
        "actions": actions,
        "players": players,  # player cell index after each action
        "pushed": pushed,  # 1 if that action pushed a box
        "solved_at": solved_at,  # number of actions after which it was first solved, or null
        "final": lv.rows(boxes, player),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = random.Random(0)
    out = []
    while len(out) < n:
        h = rng.randint(6, 10)
        nb = rng.randint(1, 3 if h >= 8 else 1)
        rows = generate(rng, h, h, nb, floor_frac=0.55)
        lv = parse(rows)
        if len(out) % 4 == 0:
            # every 4th case follows a real solution, so solves get tested too
            actions = solve(lv) or []
            actions += [rng.randrange(4) for _ in range(5)]
        else:
            actions = [rng.randrange(4) for _ in range(rng.randint(1, 120))]
        out.append(case(lv, rows, actions))
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "vectors.jsonl")
    with open(path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(out)} cases to {os.path.normpath(path)}")


if __name__ == "__main__":
    main()
