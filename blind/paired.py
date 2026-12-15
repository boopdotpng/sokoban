"""Matched goal variants and evaluation-only diagnostics for blind agents."""
from pathlib import Path

import numpy as np
import torch

from soko.env import SokobanEnv
from blind.data import ROOT, make_env, random_play
from blind.rl import play


class GoalPairs:
    def __init__(self, env, stage):
        root = Path(ROOT, "data/goal-pairs")
        self.train = env.load_levels(str(root / f"{stage}-train.txt"))
        self.test = SokobanEnv(128, max_steps=env.max_steps)
        self.test.end_on_deadlock()
        self.valid = self.test.load_levels(str(root / f"{stage}-valid.txt"))
        if len(self.train) < 16 or len(self.train)%2 or not len(self.valid) or len(self.valid)%2:
            raise ValueError("incomplete paired dataset")

    def draw(self, groups, rng):
        # Half the groups are paired. GRPO still compares attempts within one variant.
        idx = rng.choice(len(self.train)//2, groups//4, replace=False)
        return (self.train.start + 2*idx[:,None] + np.arange(2)).ravel()

    @torch.no_grad()
    def diagnose(self, agent, test, ids, device):
        board, desired = paired_rooms()
        h = agent.grid.encode(board.to(device))
        if hasattr(agent, "decide"):
            chosen = agent.decide(h, torch.zeros_like(h), greedy=True)[1]
        else:
            chosen = agent.policy(agent.grid.policy_read(h, agent.think)[0]).argmax(1)
        correct = (chosen.cpu() == desired).reshape(-1, 2)
        stats = dict(distant=float(correct.all(1).float().mean()))
        for mode in ("hidden", "scrambled"):
            play(agent, test, ids, device, greedy=True, goal_view=mode)
            stats[mode] = float(test.solved.mean())
        success = []
        for start in range(0, len(self.valid), self.test.n_envs):
            batch = np.arange(start, min(len(self.valid), start+self.test.n_envs))
            play(agent, self.test, np.resize(batch, self.test.n_envs), device, greedy=True)
            success.extend(self.test.solved[:len(batch)].tolist())
        stats["both_goals"] = float(np.array(success).reshape(-1, 2).all(1).mean())
        stats["goal_rooms"] = len(success)//2
        return stats


@torch.no_grad()
def memory_scores(grid, device):
    """Linear probes are fitted from scratch on detached states, never used for RL."""
    env = make_env("valid", 512, 97)
    obs, acts, live = random_play(env, 96, np.random.default_rng(2047), stick=.15)
    state = grid.encode(torch.tensor(obs[0], device=device))
    for a in torch.tensor(acts, device=device).long():
        state = grid.step(state, a)
    x = state.flatten(2).transpose(1, 2).float().cpu()
    x = torch.cat([x, torch.ones_like(x[:, :, :1])], -1)
    obs = torch.tensor(obs[-1]).flatten(1)
    flags = (obs[..., None] >> torch.arange(1, 4)) & 1
    fit = live[-1] & (env.level % 2 == 0)
    test = live[-1] & (env.level % 2 == 1)
    X, Y = x[fit].flatten(0,1).double(), flags[fit].flatten(0,1).double()
    w = torch.linalg.solve(X.T @ X + .01 * torch.eye(X.size(1)), X.T @ Y)
    score = x[test] @ w.float()
    recovered = score.argsort(1, descending=True).argsort(1) < flags[test].sum(1, keepdim=True)
    exact = (recovered == flags[test]).all(1).float().mean(0)
    return dict(zip(("goals96", "boxes96", "player96"), exact.tolist()))


def paired_rooms():
    # One horizontal push lane, player above the box. Moving the distant goal
    # switches the required approach side. Include all four orientations.
    env = SokobanEnv(112, max_steps=32)
    for row in range(2, 9):
        for col in (4, 5):
            for rot in range(4):
                for goal in (1, 8):
                    a = np.full((10, 10), '#')
                    a[row, 1:9] = ' '
                    a[row-1, col-1:col+2] = ' '
                    a[row-1, col], a[row, col], a[row, goal] = '@', '$', '.'
                    env.add_level([''.join(r) for r in np.rot90(a, rot)])
    ids = np.arange(env.num_levels)
    env.reset(ids, ids)
    desired = torch.tensor([int(env.solve(int(i))[0][0]) for i in ids])
    assert (desired[::2] != desired[1::2]).all()
    return torch.tensor(env.obs), desired


