"""Build short two-box pairs on the training or validation walls for that split."""
from collections import deque
from dataclasses import replace
import random
from soko.env import SokobanEnv
from soko.rules import parse, step, write_levels
from soko.search import live_cells
from blind.main import pools
from scripts.make_goal_pairs import DEST


def sample(room, rng):
    floor = sorted(set(range(100)) - room.walls)
    player, a, b = rng.sample(floor, 3)
    start = replace(room, boxes=frozenset([a, b]), player=player)
    queue = deque([(start.boxes, player, 0)])
    visited = {(start.boxes, player)}
    options = {}
    while queue:
        boxes, pos, depth = queue.popleft()
        if depth == 8:
            continue
        for action in range(4):
            new, nxt, pushed = step(start, boxes, pos, action)
            if (new, nxt) in visited:
                continue
            visited.add((new, nxt))
            queue.append((new, nxt, depth+1))
            if not pushed or new in options or new & start.boxes or player in new:
                continue
            choice = replace(start, goals=new)
            live = live_cells(choice)
            for goals, other_live in options.items():
                if len(goals & new) == 1 and goals - live and new - other_live:
                    return replace(start, goals=goals), choice
            options[new] = live


if __name__ == "__main__":
    rng = random.Random(439)
    env = SokobanEnv(1)
    train, valid = pools(env, "boxes2", 8)
    for split, ids, target in (("valid", valid, 128), ("train", train, 2048)):
        rooms = {int(i):parse(env.level_rows(int(i))) for i in ids}
        seen = set()
        pairs = []
        for _ in range(200000):
            i = int(rng.choice(ids))
            pair = sample(rooms[i], rng)
            if not pair or pair[0] in seen or pair[1] in seen:
                continue
            seen.update(pair)
            for j, lv in enumerate(pair):
                pairs.append((f"short/{i}/{len(pairs)//2}/{j}", lv.rows()))
            if len(pairs) == 2*target:
                break
        print(split,len(pairs)//2,flush=True)
        write_levels(DEST / f"2-{split}.txt", pairs)
