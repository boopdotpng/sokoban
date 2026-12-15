"""Check solvability, incompatible goals, and isolation across curriculum stages."""
from pathlib import Path
from soko.env import SokobanEnv, solve_rows
from soko.rules import parse, read_levels
from soko.search import live_cells
from zero.main import STAGES, pools

def key(lv):
    return lv.walls, lv.player, lv.boxes


seen = {"train": set(), "valid": set()}
for stage, (_, source, limit, steps) in enumerate(STAGES[1:], 2):
    env = SokobanEnv(1)
    train, valid = pools(env, source, limit)
    for split, ids in (("train", train), ("valid", valid)):
        seen[split].update(key(parse(env.level_rows(int(i)))) for i in ids)
        levels = read_levels(Path(f"data/goal-pairs/{stage}-{split}.txt"))
        assert len(levels) >= 16 and len(levels) % 2 == 0
        for i in range(0, len(levels), 2):
            a,b = [parse(rows) for _,rows in levels[i:i+2]]
            assert key(a) == key(b) and len(a.goals ^ b.goals) == 2
            assert a.goals - live_cells(b) and b.goals - live_cells(a)
            for lv in (a,b):
                sol = solve_rows(lv.rows())
                assert sol["status"] == "solved" and 0 < sol["moves"] <= (limit or steps), (stage,split,i,sol)
            seen[split].add(key(a))
        print(stage,split,len(levels)//2,flush=True)
    assert seen["train"].isdisjoint(seen["valid"]), stage
