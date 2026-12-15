"""Training data for the blind player: random play from the C++ sim.

A sequence is a starting board plus T actions. The model sees the board once,
then only its own actions. What it has to predict at every step is what it
would *feel* in each of the 4 directions, never the board itself:

    0 blocked      wall, or a box that can't move
    1 walk         the player just moves
    2 push         a box moves, boxes on goals unchanged
    3 push on      a box moves onto a goal
    4 push off     a box moves off a goal
"""

import os
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from soko.env import SokobanEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALL, GOAL, BOX, PLAYER = 1, 2, 4, 8
OUTCOMES = ("blocked", "walk", "push", "push on", "push off")
SHIFTS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right (the action encoding)

PRETRAIN = Path(ROOT) / "data/pretrain"


def dataset_id():
    """Identify both physics files, including validation used for curriculum decisions."""
    digest = hashlib.sha256()
    for split in ("train", "valid"):
        digest.update((PRETRAIN / f"{split}.txt").read_bytes())
    return digest.hexdigest()


def make_env(split: str, n_envs: int, max_steps: int) -> SokobanEnv:
    env = SokobanEnv(n_envs, max_steps=max_steps)
    path = PRETRAIN / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}, run python -m scripts.make_pretrain")
    env.load_levels(str(path))
    if not env.num_levels:
        raise ValueError(f"no levels in {path}")
    return env


def random_play(env: SokobanEnv, steps: int, rng: np.random.Generator, stick: float = 0.7):
    """Every env plays `steps` random moves from a fresh random level. Moves are
    sticky (repeat the last one with probability `stick`), so boxes actually
    get pushed around instead of the player jittering in place.

    Returns obs uint8 [T+1, N, H, W], actions uint8 [T, N], live bool [T+1, N]
    (False once the level got solved: the env freezes there)."""
    n = env.n_envs
    env.reset(np.arange(n), rng.integers(0, env.num_levels, n))
    obs = np.empty((steps + 1, n, env.h, env.w), np.uint8)
    acts = np.empty((steps, n), np.uint8)
    live = np.ones((steps + 1, n), bool)
    a = rng.integers(0, 4, n, dtype=np.uint8)
    obs[0] = env.obs
    for t in range(steps):
        fresh = rng.integers(0, 4, n, dtype=np.uint8)
        a = np.where(rng.random(n) < stick, a, fresh).astype(np.uint8)
        live[t + 1] = live[t] & ~env.done.astype(bool)
        env.step(a)
        acts[t] = a
        obs[t + 1] = env.obs
    return obs, acts, live


def outcomes(obs: torch.Tensor) -> torch.Tensor:
    """What moving in each direction would do, from the true board.
    obs uint8 [..., H, W] -> int64 [..., 4] outcome classes (see OUTCOMES)."""
    *lead, h, w = obs.shape
    x = obs.reshape(-1, h, w).long()
    pad = F.pad(x, (2, 2, 2, 2), value=WALL)  # off the grid acts like wall
    flat = pad.flatten(1)
    W = w + 4
    pr = (flat & PLAYER).ne(0).float().argmax(1)  # player cell in padded coords
    out = []
    for dr, dc in SHIFTS:
        d = dr * W + dc
        t = flat.gather(1, (pr + d)[:, None])[:, 0]
        b = flat.gather(1, (pr + 2 * d)[:, None])[:, 0]
        wall_t, box_t = (t & WALL) != 0, (t & BOX) != 0
        free_b = ((b & (WALL | BOX)) == 0)
        push = box_t & free_b
        gdelta = ((b & GOAL) != 0).long() - ((t & GOAL) != 0).long()
        o = torch.where(wall_t | (box_t & ~free_b), 0, 1)
        o = torch.where(push, torch.where(gdelta > 0, 3, torch.where(gdelta < 0, 4, 2)), o)
        out.append(o)
    return torch.stack(out, -1).reshape(*lead, 4)
