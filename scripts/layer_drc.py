"""Extrapolate individual DRC layers or ConvLSTM gates along a training trajectory."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.edit_drc import digest, rollout
from soko.env import SokobanEnv
from zero.drc import load_drc


GATES = ('input', 'forget', 'output', 'candidate')


def blocks(model):
    """Partition parameters into disjoint views. Gate order follows ConvLSTMCell.forward."""
    for name, p in model.named_parameters():
        parts = name.split('.')
        if parts[0] != 'cells':
            yield parts[0], p
        elif parts[2] in ('gates', 'pw'):
            for gate, part in zip(GATES, p.chunk(4)):
                yield f'cell{parts[1]}.{gate}', part
        else:
            yield f'cell{parts[1]}.{parts[2]}', p


@torch.no_grad()
def extrapolate(dest, source, donor, recipe):
    """Each exact cell.gate overrides its gate-wide, layer-wide and global settings."""
    if not isinstance(recipe, dict):
        raise ValueError("a recipe must be a JSON object")
    groups = list(blocks(dest))
    valid = {'all'}
    for name, _ in groups:
        valid.update([name, *name.split('.')])
    if set(recipe) - valid or not all(type(x) in (float, int) and math.isfinite(x)
                                      for x in recipe.values()):
        raise ValueError(f'invalid coefficients: {recipe}, expected groups {sorted(valid)}')
    for (name, out), (s, x), (d, y) in zip(groups, blocks(source), blocks(donor), strict=True):
        if name != s or name != d or x.shape != y.shape or out.shape != x.shape:
            raise ValueError('model architectures must match')
        keys = [name, *reversed(name.split('.')), 'all']
        alpha = next((recipe[k] for k in keys if k in recipe), 0.)
        torch.lerp(x, y, -alpha, out=out)
    if not all(p.isfinite().all() for p in dest.parameters()):
        raise ValueError('non-finite weights')


def run(args):
    inputs = [args.source, args.donor, *args.levels]
    if args.sweep:
        inputs.append(args.sweep)
    if args.jsonl and args.jsonl.exists() and any(args.jsonl.samefile(p) for p in inputs):
        raise ValueError("results file must not be an input file")
    source, config, iteration = load_drc(args.source, 'cpu')
    donor = load_drc(args.donor, 'cpu')[0]
    dest = load_drc(args.source, 'cpu')[0]
    meta = dict(source=str(args.source), donor=str(args.donor),
                sha256=digest(args.source), donor_sha256=digest(args.donor))
    if args.output:
        recipe = json.loads(args.recipe)
        extrapolate(dest, source, donor, recipe)
        with args.output.open('xb') as f:
            torch.save(dict(args=config, iter=iteration, model=dest.state_dict(),
                            edit=dict(meta, extrapolate=recipe)), f)
        return
    env = SokobanEnv(args.n, max_steps=200)
    env.end_on_deadlock()
    for path in args.levels:
        env.load_levels(path)
    levels = np.arange(args.offset, args.offset+args.n)
    if args.offset < 0 or levels[-1] >= env.num_levels:
        raise ValueError('invalid board range')
    model = load_drc(args.source, args.device)[0]
    if args.ticks:
        model.init_ticks, model.ticks = args.ticks
    recipes = json.loads(args.sweep.read_text()) if args.sweep else {'single': json.loads(args.recipe)}
    for label, recipe in recipes.items():
        start = time.monotonic()
        extrapolate(dest, source, donor, recipe)
        model.load_state_dict(dest.state_dict())
        wins, steps, dead, pushes = rollout(model, env, levels, args.device, None, 0., 0).T
        row = dict(meta, label=label, recipe=recipe, files=[str(p) for p in args.levels],
                   offset=args.offset, n=args.n, ticks=[model.init_ticks, model.ticks],
                   device=args.device, solved=int(wins.sum()), dead=int(dead.sum()),
                   wins=wins.tolist(), steps=steps.tolist(), pushes=pushes.tolist())
        if args.jsonl:
            with args.jsonl.open('a') as f:
                print(json.dumps(row), file=f)
        print(f"{label:24s} {wins.sum()}/{args.n} {100*wins.mean():.2f}% dead {dead.sum()} "
              f"{time.monotonic()-start:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('weights/drc/medium/model.pt'))
    p.add_argument('--donor', type=Path, default=Path('weights/drc/unfiltered/model.pt'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--levels', type=Path, nargs='+', default=[Path('data/boxoban-levels/hard/002.txt')])
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--n', type=int, default=384)
    p.add_argument('--ticks', type=int, nargs=2, metavar=('FIRST', 'LATER'),
                   help='override thinking ticks for evaluation only')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--recipe', help='JSON object mapping layers to extrapolation coefficients')
    group.add_argument('--sweep', type=Path, help='JSON file mapping names to recipes')
    p.add_argument('--output', type=Path, help='export one recipe instead of evaluating')
    p.add_argument('--jsonl', type=Path, help='append per-board results')
    args = p.parse_args()
    if args.output and (not args.recipe or args.jsonl or args.ticks):
        p.error('--output requires one --recipe and no --jsonl or --ticks')
    if args.n < 1 or (args.ticks and min(args.ticks) < 1):
        p.error('board and tick counts must be positive')
    torch.set_num_threads(1)
    run(args)


if __name__ == '__main__':
    main()
