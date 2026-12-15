"""Compare greedy DRC trajectories and intervene at their first different action."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soko.env import SokobanEnv
from drc.model import load_drc, select


def environment(paths, levels):
    env = SokobanEnv(len(levels), max_steps=200)
    env.end_on_deadlock()
    for path in paths:
        env.load_levels(path)
    env.reset(np.arange(len(levels)), levels)
    return env


def interventions(model, obs, own, other):
    """Only change memory entering this move. Preserve the board, weights and tick count."""
    results = {}
    for label, state in [('swap', other), ('clear', tuple(torch.zeros_like(x) for x in own))]:
        for layer in [None, *range(model.layers)]:
            patched = tuple(y if layer is None or i//2 == layer else x
                            for i, (x, y) in enumerate(zip(own, state)))
            logits = model(obs, patched)[0]
            results[label if layer is None else f'{label}{layer}'] = logits.softmax(1).cpu().numpy()
    return results


def finish(model, paths, levels, device, turn, prefix, obs, state, forced=None):
    """Replay each common prefix in the simulator, then intervene once and play to termination."""
    env = environment(paths, levels)
    for t in range(int(turn.max())-1):
        # Inactive rows cannot be paused via env.step. Grouping by turn would
        # require many tiny model calls. Reset rows to start their prefixes late.
        start = np.flatnonzero(turn.max()-turn == t)
        if len(start):
            env.reset(start, levels[start])
        env.step(prefix[np.maximum(0, t-turn.max()+turn), np.arange(len(turn))])
    np.testing.assert_array_equal(env.obs, obs.cpu().numpy())
    np.testing.assert_array_equal(env.steps, turn-1)
    while not env.done.all():
        logits, _, state = model(torch.tensor(env.obs, device=device), state)
        env.step(logits.argmax(1).cpu().numpy() if forced is None else forced)
        forced = None
    return env.solved.astype(bool).tolist()


@torch.inference_mode()
def compare(models, paths, levels, device, forks=False):
    """Save entering states once per board, only where the two policies first diverge."""
    n = len(levels)
    envs = [environment(paths, levels) for _ in models]
    states = [None, None]
    memory = [[], []]
    common = []
    ids = []
    turn = np.zeros(n, dtype=int)
    decision = np.zeros((2, n, 4))
    seen = [Counter() for _ in range(2)]
    history = [[set() for _ in levels] for _ in models]
    prefix = []
    for t in range(200):
        next_states, moves, probs = [], [], []
        for i, (model, env, state) in enumerate(zip(models, envs, states)):
            logits, _, after = model(torch.tensor(env.obs, device=device), state)
            p = logits.softmax(1).cpu().numpy()
            action = logits.argmax(1).cpu().numpy()
            next_states.append(after)
            moves.append(action)
            probs.append(p)
            for j in np.flatnonzero(env.done == 0):
                board = env.obs[j].tobytes()
                seen[i]['repeated'] += board in history[i][j]
                history[i][j].add(board)
                seen[i]['moves'] += 1
                seen[i]['confident'] += int(p[j, action[j]] >= .95)
        changed = np.flatnonzero((turn == 0) & (moves[0] != moves[1]) & (envs[0].done == 0))
        if len(changed):
            assert np.array_equal(envs[0].obs[changed], envs[1].obs[changed])
            turn[changed] = t+1
            for i in range(2):
                decision[i, changed] = probs[i][changed]
            if t:
                ids.extend(changed.tolist())
                common.append(envs[0].obs[changed])
                idx = torch.as_tensor(changed, device=device)
                for i in range(2):
                    memory[i].append(select(states[i], idx))
        prefix.append(moves[0])
        for env, actions in zip(envs, moves):
            env.step(actions)
        states = next_states
        if all(e.done.all() for e in envs):
            break

    trials = [{} for _ in levels]
    if ids:
        obs = torch.tensor(np.concatenate(common), device=device)
        before = [tuple(torch.cat(parts) for parts in zip(*m)) for m in memory]
        for i in range(2):
            check = models[i](obs, before[i])[0].argmax(1).cpu().numpy()
            assert np.array_equal(check, decision[i, ids].argmax(1))
            patch = interventions(models[i], obs, before[i], before[1-i])
            for j, k in enumerate(ids):
                trials[k]['original' if i == 0 else 'edited'] = {
                    name: p[j].tolist() for name, p in patch.items()}
        if forks:
            args = (models[0], paths, levels[ids], device, turn[ids], np.stack(prefix)[:, ids], obs)
            for label, incoming, forced in [
                ('control', before[0], None), ('swap', before[1], None),
                ('action', before[0], decision[1, ids].argmax(1))]:
                results = finish(*args, incoming, forced)
                if label == 'control' and not np.array_equal(results, envs[0].solved[ids]):
                    raise RuntimeError('unmodified replay did not reproduce original outcomes')
                for k, win in zip(ids, results):
                    trials[k].setdefault('finish', {})[label] = win
    rows = [dict(level=int(k), first=int(turn[j]), p=decision[:, j].tolist() if turn[j] else None,
                 wins=[bool(e.solved[j]) for e in envs], steps=[int(e.steps[j]) for e in envs],
                 dead=[bool(e.deadlocked[j]) for e in envs], patch=trials[j])
            for j, k in enumerate(levels)]
    return dict(stats=seen, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path)
    p.add_argument('edited', type=Path)
    p.add_argument('--levels', type=Path, nargs='+', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--n', type=int, default=64)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--forks', action='store_true', help='play out one-time interventions on original')
    args = p.parse_args()
    if args.n < 1 or args.offset < 0:
        p.error('use a positive board count and nonnegative offset')
    torch.set_num_threads(1)
    paths = [args.original, args.edited]
    models = [load_drc(path, args.device)[0] for path in paths]
    if len({(m.init_ticks, m.ticks, m.layers, m.width) for m in models}) != 1:
        p.error("models need matching ticks and state shapes")
    levels = np.arange(args.offset, args.offset+args.n)
    data = compare(models, args.levels, levels, args.device, args.forks)
    data.update(models=list(map(str, paths)), files=list(map(str, args.levels)),
                ticks=[models[0].init_ticks, models[0].ticks], device=args.device)
    with args.output.open('x') as f:
        json.dump(data, f)
    print(data['stats'], Counter(tuple(r['wins']) for r in data['rows']))


if __name__ == '__main__':
    main()
