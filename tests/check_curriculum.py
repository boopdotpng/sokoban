"""Run after generating RL puzzles and installing Boxoban."""
import numpy as np

from zero.main import STAGES, Rooms, pools
from soko.env import SokobanEnv

rng = np.random.default_rng(7)
held = {}
used = {}
for name, source, limit, steps in STAGES:
    env = SokobanEnv(128, max_steps=steps)
    train, valid = pools(env, source, limit)
    assert len(valid) == len(set(valid)) == 128
    used.setdefault(source, set()).update(train)
    held.setdefault(source, set()).update(valid)
    assert used[source].isdisjoint(held[source])
    rooms = Rooms(train, rng)
    for _ in range(50):
        batch = rooms.draw(32)
        assert len(set(batch)) == 32 and set(batch).issubset(used[source])
        wins = np.arange(32) % 9
        rooms.record(batch, wins)
        assert rooms.retry.intersection(batch) == set(batch[(wins > 0) & (wins <= 4)])
    print(name, len(train), "training rooms")
