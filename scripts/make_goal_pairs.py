"""Keep rooms together across splits. Use the solver for filtering only."""
import random
from dataclasses import replace
from pathlib import Path

from soko.env import SokobanEnv, solve_rows
from soko.rules import parse, write_levels
from soko.search import live_cells
from blind.main import STAGES, pools

DEST = Path(__file__).resolve().parents[1] / "data/goal-pairs"


def variant(lv, limit, rng):
    # A box on a dead square for the other goal set cannot be recovered.
    # Require this in both directions so one blind walk cannot visit both wins.
    hidden = lv.walls | lv.boxes | lv.goals | {lv.player}
    spots = list(set(range(100)) - hidden - live_cells(lv))
    rng.shuffle(spots)
    goals = sorted(lv.goals)
    rng.shuffle(goals)
    for i in spots:
        for g in goals:
            other = replace(lv, goals=(lv.goals - {g}) | {i})
            if g in live_cells(other):
                continue
            result = solve_rows(other.rows(), max_states=30000)
            if result["status"] == "solved" and result["moves"] <= limit:
                return other


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7941)
    for stage, (_, source, limit, steps) in enumerate(STAGES[1:], 2):
        env = SokobanEnv(1)
        train, valid = pools(env, source, limit)
        for split, ids in (("valid", valid), ("train", train)):
            pairs = []
            for idx in ids:
                original = parse(env.level_rows(int(idx)))
                other = variant(original, limit or steps, rng)
                if other is None:
                    continue
                if rng.randrange(2):
                    original, other = other, original
                pairs.extend([(f"{source}/{idx}/a", original.rows()), (f"{source}/{idx}/b", other.rows())])
                if len(pairs) >= 4096:
                    break
            print(stage, split, len(pairs)//2, flush=True)
            write_levels(DEST / f"{stage}-{split}.txt", pairs)


if __name__ == "__main__":
    main()
