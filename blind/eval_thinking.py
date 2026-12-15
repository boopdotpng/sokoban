"""Compare greedy paths on the same validation rooms plus sampled solve rates."""
import sys
from pathlib import Path

import numpy as np
import torch

from soko.env import SokobanEnv
from blind.main import pools
from blind.rl import load_agent, play


def compare(paths):
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = SokobanEnv(128, max_steps=96)
    env.end_on_deadlock()
    _, ids = pools(env, "boxes2", None)
    optimal = np.array([len(env.solve(int(i))[0]) for i in ids])
    results = {}
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        agent = load_agent(ck).to(device, memory_format=torch.channels_last)
        play(agent, env, ids, device, greedy=True)
        lengths = np.where(env.solved, env.steps, 0)
        sampled = []
        for seed in range(8):
            torch.manual_seed(9000 + seed)
            play(agent, env, ids, device)
            sampled.append(env.solved.copy())
        results[str(Path(path).parent)] = (lengths, np.mean(sampled), agent.think)
    common = np.logical_and.reduce([x > 0 for x, _, _ in results.values()])
    print(f"Common greedy solves {common.sum()}/{len(ids)}")
    if common.any():
        print(f"Mean optimal on common solves {optimal[common].mean():.2f}")
    for name, (lengths, sampled, think) in results.items():
        ok = lengths > 0
        print(f"{name}  loops {think}  greedy {ok.sum()}/128  sampled {sampled:.2%}  "
              f"optimal paths {(lengths == optimal).sum()}  "
              f"mean on common {lengths[common].mean() if common.any() else float('nan'):.2f}")


if __name__ == "__main__":
    compare(sys.argv[1:])
