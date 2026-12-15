"""Runs every test vector through the C++ batched env at once (one env per case)
and checks player positions, pushes and solves step by step.

    python -m tests.check_sim_env
"""

import json
import os
import sys

import numpy as np

from soko.env import SokobanEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cases = [json.loads(l) for l in open(os.path.join(ROOT, "tests", "vectors.jsonl"))]
T = max(len(c["actions"]) for c in cases)
env = SokobanEnv(len(cases), 10, 10, max_steps=T + 1)
ids = [env.add_level(c["level"]) for c in cases]
env.reset(np.arange(len(cases)), ids)

# vectors index cells by the level's own width; the env pads every level to 10 wide
def padded(c, i):
    w = max(len(r) for r in c["level"])
    return (i // w) * env.w + i % w


bad = 0
for i, c in enumerate(cases):
    if env.level_rows(ids[i]) != [r.rstrip() for r in c["level"]]:
        bad += 1
        print(f"case {i}: level text round trip differs")
for t in range(T):
    acts = np.array([c["actions"][t] if t < len(c["actions"]) else 0 for c in cases], dtype=np.uint8)
    env.step(acts)
    for i, c in enumerate(cases):
        # the env freezes once solved, the vectors keep going: compare up to the solve
        end = c["solved_at"] or len(c["actions"])
        if t >= end:
            continue
        if env.player[i] != padded(c, c["players"][t]) or env.pushed[i] != c["pushed"][t]:
            bad += 1
            print(f"case {i} step {t}: player {env.player[i]} pushed {env.pushed[i]}, expected {c['players'][t]} {c['pushed'][t]}")
        if bool(env.solved[i]) != (c["solved_at"] == t + 1):
            bad += 1
            print(f"case {i} step {t}: solved {env.solved[i]}")
print(f"{bad} mismatches" if bad else f"C++ env: all {len(cases)} cases match")
sys.exit(1 if bad else 0)
