import numpy as np
import torch
import torch.nn.functional as F

from soko.env import SokobanEnv
from blind.data import WALL, GOAL, BOX, PLAYER, SHIFTS, outcomes, random_play


def box_dependent(obs: torch.Tensor) -> torch.Tensor:
    """bool [..., 4]: a box sits next to the player in that direction. These are
    the predictions that need the model to know where the boxes are *now*,
    not just where the walls are."""
    *lead, h, w = obs.shape
    x = F.pad(obs.reshape(-1, h, w).long(), (1, 1, 1, 1), value=WALL).flatten(1)
    W = w + 2
    pr = (x & PLAYER).ne(0).float().argmax(1)
    dep = [(x.gather(1, (pr + dr * W + dc)[:, None])[:, 0] & BOX) != 0 for dr, dc in SHIFTS]
    return torch.stack(dep, -1).reshape(*lead, 4)


def frozen_boxes(obs: torch.Tensor) -> torch.Tensor:
    """The cheat's board: every box still where it started, the player where it
    really is. obs [T+1, N, H, W] -> same shape."""
    return (obs[:1] & (WALL | GOAL | BOX)) | (obs & PLAYER)


def batch(env: SokobanEnv, steps: int, rng: np.random.Generator, device) -> dict:
    """One batch on `device`:
        obs [T+1,N,H,W]  actions [T,N]  live [T+1,N]
        target [T+1,N,4]   true outcomes (what the model predicts)
        box_dep [T+1,N,4]  a box is next to the player in that direction
        mem_dep [T+1,N,4]  the frozen-boxes cheat gets this one wrong: only a model
                           that remembers its own pushes can get it right"""
    obs, acts, live = random_play(env, steps, rng)
    obs = torch.from_numpy(obs).to(device)
    target = outcomes(obs)
    return {
        "obs": obs,
        "actions": torch.from_numpy(acts).to(device).long(),
        "live": torch.from_numpy(live).to(device),
        "target": target,
        "box_dep": box_dependent(obs),
        "mem_dep": outcomes(frozen_boxes(obs)) != target,
    }
