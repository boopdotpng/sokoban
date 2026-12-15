"""Collect per-cell DRC activations with square-level labels, for SAE training and analysis.

One vector per (game, move, non-wall cell): h and c of every layer at that cell after the
move's thinking ticks (3 layers x (h, c) x 32 = 192 dims for the default model).

Labels per vector (from the greedy trajectory, as in Bush et al. / Taufeeque et al.):
  flags     cell contents bitmask (1 wall, 2 goal, 4 box, 8 player)
  approach  direction the agent will next ENTER this cell (0 up 1 down 2 left 3 right, -1 never)
  push      direction a box will next be pushed OFF this cell (-1 never)
Per move: action, value, top-1 prob, and solver status: 0 = still solvable, 1 = already
unsolvable (after the point of no return), -1 = unknown. Per game: outcome.

    python interp/sae_collect.py weights/drc/medium/model.pt \
        --levels data/boxoban-levels/hard/001.txt data/boxoban-levels/medium/valid/000.txt \
        --n 1000 1000 --out runs/interp/sae/train.npz
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from failure_anatomy import find_pnr
from soko.env import SokobanEnv
from drc.model import load_drc

DIRS = np.array([-10, 10, -1, 1])


@torch.inference_mode()
def play(model, path, start, n, device, max_steps):
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    levels = env.load_levels(path)
    assert len(levels) >= start + n, f"{path}: only {len(levels)} levels"
    env.reset(np.arange(n), np.arange(start, start + n))
    state, alive = None, np.ones(n, bool)
    obs, acts, vals, topp, states, entering = [], [], [], [], [], []
    final = np.zeros((n, 10, 10), np.uint8)
    while alive.any():
        o = env.obs.copy()
        logits, value, state = model(torch.tensor(o, device=device), state)
        a = logits.argmax(1).cpu().numpy()
        # [n, 192, 100]: per layer h then c.
        s = torch.cat([x.float().flatten(2) for x in state], 1).half().cpu().numpy()
        obs.append(o); acts.append(a); vals.append(value.cpu().numpy())
        topp.append(logits.softmax(1).amax(1).cpu().numpy()); states.append(s); entering.append(alive.copy())
        env.step(a)
        ended = alive & env.done.astype(bool)
        final[ended] = env.obs[ended]
        alive &= ~ended
    won = env.solved.astype(bool).copy()
    return [np.stack(x, 1) for x in (obs, acts, vals, topp, states, entering)] + [final, won]


def square_labels(boards, final, actions):
    """Backward pass: next agent entry direction and next box push-off direction per cell."""
    t_len = len(actions)
    seq = list(boards) + [final]
    player = [int(np.flatnonzero(b.ravel() & 8)[0]) for b in seq]
    approach = np.full((t_len, 100), -1, np.int8)
    push = np.full((t_len, 100), -1, np.int8)
    nxt_a = np.full(100, -1, np.int8)
    nxt_p = np.full(100, -1, np.int8)
    for t in range(t_len - 1, -1, -1):
        p0, p1 = player[t], player[t + 1]
        if p1 != p0:
            nxt_a[p1] = actions[t]
            if ((seq[t + 1] & 4) != (seq[t] & 4)).any():
                nxt_p[p1] = actions[t]  # the box sat where the player now stands
        approach[t] = nxt_a
        push[t] = nxt_p
    return approach, push


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--levels", nargs="+", required=True)
    ap.add_argument("--n", nargs="+", type=int, required=True)
    ap.add_argument("--stride", type=int, default=1, help="keep every k-th move")
    ap.add_argument("--chunk", type=int, default=250, help="games per batch (bounds memory)")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-states", type=int, default=2_000_000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    assert len(args.n) == len(args.levels)
    model, _, it = load_drc(args.checkpoint, args.device)

    X, V = [], {k: [] for k in ("game", "step", "row", "cell", "flags", "approach", "push")}
    S = {k: [] for k in ("game", "step", "action", "value", "top_p", "lost")}
    games = {k: [] for k in ("source", "level", "won", "pnr", "length")}
    g0, cache = 0, {}
    for src, (path, total) in enumerate(zip(args.levels, args.n)):
      wins = 0
      for start in range(0, total, args.chunk):
        n = min(args.chunk, total - start)
        obs, acts, vals, topp, states, alive, final, won = play(model, path, start, n, args.device, args.max_steps)
        wins += won.sum()
        T = alive.sum(1)
        for i in range(n):
            t = int(T[i]); g = g0 + start + i
            pnr, unknown = (None, False) if won[i] else find_pnr(obs[i, :t], final[i], cache, args.max_states)
            approach, push = square_labels(obs[i, :t], final[i], acts[i, :t])
            lost = np.zeros(t, np.int8) if pnr is None else (np.arange(t) >= pnr).astype(np.int8)
            if unknown:
                lost[:] = -1
            for k in range(0, t, args.stride):
                cells = np.flatnonzero((obs[i, k].ravel() & 1) == 0)
                row = len(S["game"])
                S["game"].append(g); S["step"].append(k); S["action"].append(acts[i, k])
                S["value"].append(vals[i, k]); S["top_p"].append(topp[i, k]); S["lost"].append(lost[k])
                X.append(states[i, k][:, cells].T)
                m = len(cells)
                V["game"].append(np.full(m, g, np.int32)); V["step"].append(np.full(m, k, np.int16))
                V["row"].append(np.full(m, row, np.int32)); V["cell"].append(cells.astype(np.int8))
                V["flags"].append(obs[i, k].ravel()[cells]); V["approach"].append(approach[k, cells])
                V["push"].append(push[k, cells])
            games["source"].append(src); games["level"].append(start + i); games["won"].append(bool(won[i]))
            games["pnr"].append(-1 if pnr is None else pnr); games["length"].append(t)
      print(f"{path}: n={total} won={wins/total:.3f} vectors so far={sum(len(x) for x in X):,}", flush=True)
      g0 += total

    out = dict(X=np.concatenate(X).astype(np.float16))
    out.update({f"v_{k}": np.concatenate(v) for k, v in V.items()})
    out.update({f"s_{k}": np.array(v) for k, v in S.items()})
    out.update({f"g_{k}": np.array(v) for k, v in games.items()})
    out["sources"] = np.array(args.levels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"saved {args.out}: X {out['X'].shape}, {out['X'].nbytes/1e9:.2f} GB, moves {len(out['s_game']):,}")


if __name__ == "__main__":
    main()
