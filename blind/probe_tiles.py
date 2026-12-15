"""Fit linear tile decoders on frozen memory. None of these labels enter training."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from blind.data import make_env
from blind.model import Grid
from blind.rl import load_agent
from blind.paired import paired_rooms


def describe(scores, flags, distance, bit):
    truth = (flags & bit) != 0
    # Supply only the count, then rank all 100 locations for each board.
    ranks = scores.argsort(1, descending=True).argsort(1)
    pred = ranks < truth.sum(1, keepdim=True)
    def recall(mask):
        return round(100 * (pred & truth & mask).sum().item() / (truth & mask).sum().item(), 2)
    if bit == 8:
        return recall(distance == 0)
    return [recall(distance <= 2), recall(distance >= 3), round(100*(truth == pred).all(1).float().mean().item(), 2)]


@torch.no_grad()
def probe(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if 'policy.1.weight' in ck['model']:
        agent = load_agent(ck).eval()
        grid = agent.grid
        boards, desired = paired_rooms()
        h = grid.encode(boards)
        probs = agent.policy(grid.policy_read(h, agent.think)[0]).softmax(1)
        correct = (probs.argmax(1) == desired).reshape(-1, 2)
        tv = (probs[::2] - probs[1::2]).abs().sum(1) / 2
        print("goal flip: both first moves correct", correct.all(1).sum().item(), "/56",
              "mean probability shift", round(tv.mean().item(), 4))
    else:
        grid = Grid(**ck.get("architecture", {})).eval()
        grid.load_state_dict(ck['model'])
    env = make_env("valid", 1000, 301)
    ids = np.arange(1000)
    env.reset(ids, ids)
    state = grid.encode(torch.tensor(env.obs))
    rng = np.random.default_rng(973)
    cells = torch.arange(100)
    examples = {}
    print(path, "step, n, walls/goals/boxes [near recall, far recall, entire set exact], player exact (%)")
    for t in range(301):
        if t in (0, 16, 48, 96, 300):
            fit = (ids < 600) & (env.done == 0)
            test = (ids >= 600) & (env.done == 0)
            obs = torch.tensor(env.obs).flatten(1)
            flags = (obs[..., None] >> torch.arange(4)) & 1
            x = state.flatten(2).transpose(1, 2)
            x = torch.cat((x, torch.ones_like(x[:, :, :1])), 2)
            X = x[fit].flatten(0, 1).double()
            Y = flags[fit].flatten(0, 1).double()
            weights = torch.linalg.solve(X.T @ X + .01 * torch.eye(X.size(1)), X.T @ Y)
            scores = x[test] @ weights.float()
            # Keep a small sample of actual and decoded flags for inspection.
            rank = scores.argsort(1, descending=True).argsort(1)
            marked = rank < flags[test].sum(1, keepdim=True)
            decoded = (marked.long() << torch.arange(4)).sum(2)
            for j, level in enumerate(ids[test][:24]):
                def encode(values):
                    return "".join(format(int(v), "x") for v in values.tolist())
                examples.setdefault(int(level), {})[t] = [encode(obs[test][j]), encode(decoded[j])]
            p = torch.tensor(env.player[test])[:, None]
            d = torch.maximum((cells//10 - p//10).abs(), (cells%10 - p%10).abs())
            print(t, test.sum(), *[describe(scores[:,:,k], obs[test], d, 1 << k) for k in range(4)], flush=True)
        if t < 300:
            a = rng.integers(4, size=1000, dtype=np.uint8)
            env.step(a)
            state = grid.step(state, torch.tensor(a).long())


    Path(path).with_name("tile-examples.json").write_text(json.dumps(examples))


if __name__ == '__main__':
    torch.set_num_threads(4)
    for path in sys.argv[1:]:
        probe(path)
