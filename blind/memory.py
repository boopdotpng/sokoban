"""Can the model distinguish a push from a walk after the same return trip?"""
import numpy as np
import torch

from blind.data import make_env, outcomes


def pairs(device, steps=32):
    env = make_env("valid", 1, steps + 1)
    n = env.num_levels
    env = make_env("valid", n, steps + 1)
    env.reset(np.arange(n), np.arange(n))
    board = torch.tensor(env.obs)
    initial = outcomes(board)
    # Pushable ahead, free behind. Either two-move prefix returns us to start.
    i, d = torch.where((initial >= 2) & (initial[:, [1, 0, 3, 2]] == 1))
    # A one-box push onto the only goal ends the episode before the return trip.
    keep = (initial[i, d] != 3) | ((board[i] & 4).ne(0).sum((1, 2)) > 1)
    i, d = i[keep], d[keep]
    push = torch.stack([d, d ^ 1])
    walk = push.flip(0)
    prefix = torch.cat([push, walk], dim=1)
    actions = torch.cat([prefix, walk.repeat(steps // 2 - 1, 2)])
    return tuple(x.to(device) for x in (board[i].repeat(2, 1, 1), actions, d, initial[i, d]))


@torch.no_grad()
def evaluate(model, cases):
    board, actions, direction, unchanged = cases
    pred = torch.cat([model(b, a).argmax(-1) for b, a in zip(board.split(32), actions.split(32, 1))], 1)
    rows = torch.arange(len(board), device=board.device)
    pushed, walked = pred[:, rows, direction.repeat(2)].chunk(2, dim=1)
    both = (pushed == 1) & (walked == unchanged)
    return {t: round(both[t].float().mean().item(), 4) for t in (2, 4, 8, 16, 32, 64, 100, 128, 200, 300) if t < len(pred)}
