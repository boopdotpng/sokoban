"""Compare policies on identical one-box RL holdout levels and sampling seeds."""
import sys
from pathlib import Path

import numpy as np
import torch

from blind.rl import load_agent, make_game, play


def compare(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    args = ck["args"]
    agent = load_agent(ck)
    env = make_game(256, args["steps"])
    for greedy in (True, False):
        results = []
        for seed in range(1 if greedy else 10):
            torch.manual_seed(123 + seed)
            play(agent, env, np.arange(256), "cpu", greedy)
            results.append((env.solved.mean(), env.deadlocked.mean()))
        wins, dead = np.mean(results, axis=0)
        print(f"{Path(path).parent.name}  {'greedy' if greedy else 'sampled'}  "
              f"solved {wins:.2%}  deadlocked {dead:.2%}  timeout {1-wins-dead:.2%}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for model in sys.argv[1:]:
        compare(model)
