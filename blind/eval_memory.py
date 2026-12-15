"""Evaluate a saved Grid on longer histories and a separate validation file."""
import sys
import numpy as np
import torch

from soko.env import SokobanEnv
from blind.data import random_play, outcomes
from blind.memory import pairs, evaluate
from blind.model import Grid


@torch.no_grad()
def main(path):
    torch.set_num_threads(4)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Grid(**checkpoint.get("architecture", {}))
    model.load_state_dict(checkpoint["model"])
    print("iteration", checkpoint["iter"])
    print("paired accuracy", evaluate(model, pairs("cpu", 300)))
    env = SokobanEnv(512, max_steps=301)
    env.load_levels("data/boxoban-levels/unfiltered/valid/001.txt")
    obs, moves, live = random_play(env, 300, np.random.default_rng(42), stick=0.15)
    target = outcomes(torch.from_numpy(obs))
    actions = torch.from_numpy(moves).long()
    boards = torch.from_numpy(obs[0])
    pred = torch.cat([model(b, a).argmax(-1) for b, a in zip(boards.split(16), actions.split(16, 1))], 1)
    correct = pred == target
    for t in (0, 16, 32, 64, 100, 128, 200, 300):
        mask = torch.from_numpy(live[t])
        acc = correct[t, mask].float().mean()
        perfect = correct[:t + 1, mask].all(2).all(0).float().mean()
        print(f"move {t:3d}   accuracy {acc:.3%}   perfect histories {perfect:.2%}   live {mask.sum()}")


if __name__ == "__main__":
    main(sys.argv[1])
