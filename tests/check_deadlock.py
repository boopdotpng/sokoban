"""The env's `deadlocked` flag must never fire on a position that can still be
solved. Plays random games on Boxoban levels; every time the flag fires, the
exact solver must agree the position is lost. Also reports how many lost
positions the cheap checks catch (recall), sampled at the end of episodes.

    python -m tests.check_deadlock
"""
import os
import sys

import numpy as np

from soko.env import SokobanEnv, solve_rows

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

N = 256
env = SokobanEnv(N, max_steps=60)
env.load_levels(os.path.join(ROOT, "data", "boxoban-levels", "unfiltered", "valid", "000.txt"))
rng = np.random.default_rng(0)


def solvable(i):
    return solve_rows(env.render(i).split("\n"))["status"] == "solved"


false_alarms = flagged = lost = caught = 0
for rnd in range(8):
    env.reset(np.arange(N), rng.integers(0, env.num_levels, N))
    seen = np.zeros(N, bool)
    for t in range(env.max_steps):
        env.step(rng.integers(0, 4, N, dtype=np.uint8))
        for i in np.flatnonzero(env.deadlocked & ~seen):
            seen[i] = True
            flagged += 1
            if solvable(i):
                false_alarms += 1
                print("flag fired on a solvable position:\n" + env.render(i))
    for i in range(N):  # recall: of the end positions that are truly lost, how many were flagged?
        if not env.solved[i] and not solvable(i):
            lost += 1
            caught += bool(env.deadlocked[i])
print(f"flag fired {flagged} times, {false_alarms} on solvable positions")
print(f"cheap checks caught {caught} of {lost} truly lost end positions ({100 * caught / max(lost, 1):.0f}%)")
sys.exit(1 if false_alarms else 0)
