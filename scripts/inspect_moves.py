"""Turn selected cases from trace_drc.py into an offline, paired move inspector."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.trace_drc import environment
from zero.drc import load_drc


@torch.inference_mode()
def trace(model, paths, levels):
    env = environment(paths, levels)
    frames = [[] for _ in levels]
    seen = [{} for _ in levels]
    state = None
    while not env.done.all():
        obs = torch.tensor(env.obs)
        count = model.init_ticks if state is None else model.ticks
        # Repeating one sweep holds the board fixed. Intermediate policy and
        # value readouts are probes. Only the last one acts on the simulator.
        ticks = []
        for _ in range(count):
            logits, value, state = model(obs, state, ticks=1, init_ticks=1)
            norms = torch.stack([x.norm(dim=1) for x in state[::2]], 1)
            ticks.append((logits.softmax(1).numpy(), value.numpy(), norms.numpy()))
        action = logits.argmax(1).numpy()
        live = np.flatnonzero(env.done == 0)
        env.step(action)
        for i in live:
            board = obs[i].numpy()
            turn = len(frames[i])+1
            last = seen[i].get(board.tobytes())
            seen[i][board.tobytes()] = turn
            probes = [dict(p=p[i].round(6).tolist(), v=round(float(v[i]), 3),
                           h=np.round(h[i].reshape(model.layers, -1).astype(float), 2).tolist())
                      for p, v, h in ticks]
            frames[i].append(dict(board=board.ravel().tolist(), a=int(action[i]), push=bool(env.pushed[i]),
                                  revisit=last, ticks=probes))
    return [dict(frames=f, end='Solved' if env.solved[i] else 'Deadlock' if env.deadlocked[i] else 'Timeout',
                 final=env.obs[i].ravel().tolist()) for i, f in enumerate(frames)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scan', type=Path)
    p.add_argument('--boards', type=int, nargs='+', required=True, help='indices in concatenated files')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = json.loads(args.scan.read_text())
    rows = {r['level']: r for r in data['rows']}
    levels = np.asarray(args.boards)
    env = environment(data['files'], levels)
    models = [load_drc(path, 'cpu')[0] for path in data['models']]
    rollouts = [trace(model, data['files'], levels) for model in models]
    examples = []
    for k, pair in zip(args.boards, zip(*rollouts)):
        r = rows[k]
        a,b = [x['frames'] for x in pair]
        first = next((i for i,(x,y) in enumerate(zip(a,b),1) if x['a'] != y['a']), 0)
        if (first != r['first'] or [x['end']=='Solved' for x in pair] != r['wins']
                or [len(a), len(b)] != r['steps']):
            raise ValueError(f'board {k}: CPU replay differs from scanned run')
        if first:
            assert a[first-1]['board'] == b[first-1]['board']
            np.testing.assert_allclose([f[first-1]['ticks'][-1]['p'] for f in [a,b]], r['p'], atol=.005)
        examples.append(dict(id=k, name=env.level_name(k), first=first, pair=pair, patch=r['patch']))
    report = dict(examples=examples, width=models[0].width, models=data['models'], files=data['files'], ticks=data['ticks'])
    template = (Path(__file__).resolve().parents[1]/'viewer'/'decisions.html').read_text()
    with args.output.open('x') as f:
        f.write(template.replace('/*REPORT*/null', json.dumps(report, separators=(',',':')).replace('<',r'\u003c')))


if __name__ == '__main__':
    main()
