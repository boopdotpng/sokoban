"""Edit a DRC inference checkpoint or compare rollouts at a fixed attempt budget."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soko.env import SokobanEnv
from drc.model import FORWARD, load_drc, select


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@torch.no_grad()
def orient(model, sym):
    """Run the policy of a transformed board in the original coordinate frame."""
    if sym not in range(8):
        raise ValueError("sym must be in 0..7")
    # Undo the mirror, then undo the rotation on every spatial filter.
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            w = layer.weight
            x = w.flip(-1) if sym >= 4 else w
            w.copy_(x.rot90(-(sym % 4), (-2, -1)))
    for tensor in (model.policy.weight, model.policy.bias):
        tensor.copy_(tensor[FORWARD[sym]])


@torch.no_grad()
def edit(model, *, wall=1., goal=1., box=1., player=1., forget=0., write=1.,
         gain=1., sym=0, donor=None, mix=0.):
    """In-place on a fresh CPU model. A negative mix extrapolates away from donor."""
    if mix:
        if donor is None:
            raise ValueError("mix requires a donor")
        other = donor.state_dict()
        for k, v in model.state_dict().items():
            if v.shape != other[k].shape:
                raise ValueError(f"donor shape mismatch at {k}")
            v.lerp_(other[k], mix)
    model.encoder[0].weight.mul_(torch.tensor([wall, goal, box, player])[None, :, None, None])
    w = model.width
    for cell in model.cells:
        gates = cell.pw if model.separable else cell.gates
        gates.bias[w:2*w].add_(forget)
        gates.weight[3*w:].mul_(write)
    model.policy.weight.mul_(gain)
    model.policy.bias.mul_(gain)
    orient(model, sym)
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("non-finite weights")


def export(args):
    model, config, iteration = load_drc(args.source, 'cpu')
    params = {k: getattr(args, k) for k in
              ('wall', 'goal', 'box', 'player', 'forget', 'write', 'gain', 'sym', 'mix')}
    recipe = dict(params, source=str(args.source), sha256=digest(args.source))
    donor = None
    if args.donor:
        donor = load_drc(args.donor, 'cpu')[0]
        recipe.update(donor=str(args.donor), donor_sha256=digest(args.donor))
    edit(model, donor=donor, **params)
    # Training state belongs to the source weights. Export only what load_drc needs.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        torch.save(dict(args=config, iter=iteration, model=model.state_dict(), edit=recipe), f)
    print(args.output, json.dumps(recipe))


@torch.inference_mode()
def rollout(model, env, levels, device, noise, temperature, opening):
    env.reset(np.arange(len(levels)), levels)
    ids = np.arange(len(levels))
    state = None
    first_push = np.full(len(ids), -1, dtype=int)
    for t in range(env.max_steps):
        if t and t % 16 == 0:
            live = np.flatnonzero(env.done[ids] == 0)
            if not len(live):
                break
            ids = ids[live]
            state = select(state, torch.as_tensor(live, device=device))
        logits, _, state = model(torch.as_tensor(env.obs[ids], device=device), state)
        scores = logits.cpu().numpy()
        if temperature and t < opening:
            scores = scores + temperature * noise[t, ids]
        actions = np.zeros(len(levels), dtype=np.uint8)
        actions[ids] = scores.argmax(1)
        env.step(actions)
        pushed = (env.pushed != 0) & (first_push < 0)
        # After a push, the player's position identifies the box's old cell.
        first_push[pushed] = 4 * env.player[pushed] + actions[pushed]
    return np.stack((env.solved, env.steps, env.deadlocked, first_push), axis=1)


def evaluate(args):
    if (args.n < 1 or args.offset < 0 or args.attempts < 1 or args.opening < 0
            or not math.isfinite(args.temperature) or args.temperature < 0):
        raise ValueError("invalid rollout settings")
    if args.jsonl and args.jsonl.exists():
        if any(args.jsonl.samefile(p) for p in [args.levels, *args.checkpoints]):
            raise ValueError("results file must not be an input file")
    syms = range(8) if args.d4 else [0]
    env = SokobanEnv(args.n, max_steps=200)
    env.end_on_deadlock()
    levels = np.arange(args.offset, args.offset + args.n)
    if levels[-1] >= len(env.load_levels(args.levels)):
        raise ValueError("board range exceeds file")
    for path in args.checkpoints:
        model, _, iteration = load_drc(path, 'cpu')
        base = {k: v.clone() for k, v in model.state_dict().items()}
        rng = np.random.default_rng(args.seed)
        attempts = []
        for sym in syms:
            model.cpu().load_state_dict(base)
            orient(model, sym)
            model.to(args.device, memory_format=torch.channels_last)
            for _ in range(args.attempts):
                # Common random numbers across checkpoints, independent across attempts.
                noise = rng.gumbel(size=(min(200, args.opening), args.n, 4)) if args.temperature else None
                attempts.append(rollout(model, env, levels, args.device, noise, args.temperature, args.opening))
        # Convert [attempt, board, metric] to [metric, board, attempt].
        wins, steps, dead, pushes = np.stack(attempts).transpose(2, 1, 0)
        distinct = [len(set(row) - {-1}) for row in pushes]
        summary = dict(checkpoint=str(path), sha256=digest(path), iteration=iteration,
                       levels=str(args.levels), offset=args.offset, n=args.n, device=args.device,
                       ticks=[model.init_ticks, model.ticks], d4=args.d4, attempts=len(attempts),
                       seed=args.seed, temperature=args.temperature, opening=args.opening,
                       per_attempt=wins.sum(0).tolist(), mean_solve=float(wins.mean()),
                       solved=int(wins.any(1).sum()), deadlock=float(dead.mean()),
                       first_pushes=float(np.mean(distinct)))
        print(json.dumps(summary), flush=True)
        if args.jsonl:
            with args.jsonl.open("a") as f:
                print(json.dumps(dict(summary, wins=wins.tolist(), steps=steps.tolist(),
                                      pushes=pushes.tolist())), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    e = sub.add_parser('edit', help="write a new inference-only .pt")
    e.set_defaults(func=export)
    e.add_argument("source", type=Path)
    e.add_argument("output", type=Path)
    e.add_argument("--donor", type=Path)
    e.add_argument("--mix", type=float, default=0., help="source + mix * (donor - source)")
    for name in ('wall', 'goal', 'box', 'player'):
        e.add_argument('--'+name, type=float, default=1., help=f"scale {name} encoder kernels")
    e.add_argument('--write', type=float, default=1., help="scale ConvLSTM candidate kernels")
    e.add_argument('--gain', type=float, default=1., help="scale policy logits via weights and bias")
    e.add_argument('--forget', type=float, default=0., help="add to ConvLSTM forget biases")
    e.add_argument('--sym', type=int, choices=range(8), default=0, help="encode a D4 orientation")
    b = sub.add_parser('eval', help="evaluate each checkpoint independently on original boards")
    b.set_defaults(func=evaluate)
    b.add_argument('checkpoints', type=Path, nargs='+')
    b.add_argument('--device', default='cpu')
    b.add_argument('--levels', type=Path, default=Path('data/boxoban-levels/hard/000.txt'))
    b.add_argument('--offset', type=int, default=0)
    b.add_argument('--n', type=int, default=256)
    b.add_argument('--seed', type=int, default=41)
    b.add_argument('--temperature', type=float, default=0., help='0 for greedy')
    b.add_argument('--opening', type=int, default=200, help='sample this many moves, then greedy')
    b.add_argument('--attempts', type=int, default=1, help='attempts per orientation')
    b.add_argument('--d4', action='store_true', help='try eight weight orientations')
    b.add_argument('--jsonl', type=Path, help='append per-board results to this file')
    args = p.parse_args()
    torch.set_num_threads(1)
    args.func(args)


if __name__ == '__main__':
    main()
