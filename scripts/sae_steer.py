"""Causal test of an SAE feature: suppress or inject it in the DRC's per-cell state while it plays.

Error-preserving edits in raw activation space at every move (after the thinking ticks):
  suppress: x -= a_f(x) * d_f       (remove the feature's contribution, keep SAE error)
  inject:   x += alpha * d_f        (on every floor cell, from the first move)
  clamp:    x += (alpha - a_f(x)) * d_f
where d_f is the feature's decoder direction mapped back to raw units. A random direction with
the same raw norm is the control for "any push of this size breaks the agent".

    python scripts/sae_steer.py runs/interp/sae/m2048-k16.pt --feature 6
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from sae_analyze import load_sae
from soko.env import SokobanEnv
from zero.drc import load_drc, pool


@torch.inference_mode()
def play(model, sae, levels, n, device, mode, f, alpha=0.0, direction=None, max_steps=200):
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(levels)
    env.reset(np.arange(n), np.arange(n))
    L, W = model.layers, model.width
    d_raw = (sae.W_d[f] * sae.sd) if direction is None else direction  # [192]
    state, alive = None, np.ones(n, bool)
    seen = [set() for _ in range(n)]
    revisits = np.zeros(n); moves = np.zeros(n)
    f_trace = []
    while alive.any():
        o = env.obs.copy()
        for i in np.flatnonzero(alive):
            k = o[i].tobytes()
            revisits[i] += k in seen[i]; moves[i] += 1; seen[i].add(k)
        obs = torch.tensor(o, device=device)
        logits, _, state = model(obs, state)
        flat = torch.cat([x.float().flatten(2) for x in state], 1)       # [n, 192, 100]
        cells = flat.permute(0, 2, 1)                                      # [n, 100, 192]
        floor = ((obs.flatten(1) & 1) == 0)
        z = sae.encode(sae.normalize(cells[floor]))
        a = z[:, f]
        f_trace.append(float(a.mean()))
        if mode != "none":
            v = cells[floor]
            if mode == "suppress":
                v = v - a[:, None] * d_raw
            elif mode == "inject":
                v = v + alpha * d_raw
            elif mode == "clamp":
                v = v + (alpha - a)[:, None] * d_raw
            new = cells.clone()
            new[floor] = v
            new = new.permute(0, 2, 1).reshape(n, 2 * L, W, 10, 10)
            state = tuple(new[:, j].to(state[j].dtype).contiguous(memory_format=torch.channels_last)
                          for j in range(2 * L))
            planes = (obs[..., None] & model.bits).ne(0).permute(0, 3, 1, 2)
            h = state[-2]
            player = (h * planes[:, 3:4]).sum((2, 3))
            logits = model.policy(model.head(torch.cat((player, pool(h)), 1))).float()
        env.step(logits.argmax(1).cpu().numpy())
        alive &= ~env.done.astype(bool)
    won = env.solved.astype(bool); dead = env.deadlocked.astype(bool) & ~won
    return dict(mode=mode, alpha=alpha, won=float(won.mean()), deadlock=float(dead.mean()),
                timeout=float((~won & ~dead).mean()), revisit_frac=float(revisits.sum() / moves.sum()),
                mean_len=float(moves.mean()), mean_feature_act=float(np.mean(f_trace))), won


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sae", type=Path)
    ap.add_argument("--feature", type=int, required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--checkpoint", type=Path, default=Path("weights/drc/medium/model.pt"))
    ap.add_argument("--levels", default="data/boxoban-levels/hard/002.txt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    sae, _ = load_sae(args.sae, args.device)
    model, _, _ = load_drc(args.checkpoint, args.device)
    f = args.feature
    rows = []
    base, won0 = play(model, sae, args.levels, args.n, args.device, "none", f)
    rows.append(base)
    sup, won1 = play(model, sae, args.levels, args.n, args.device, "suppress", f)
    sup["gained"], sup["lost"] = int((won1 & ~won0).sum()), int((won0 & ~won1).sum())
    rows.append(sup)
    g = torch.Generator().manual_seed(0)
    d_f = sae.W_d[f] * sae.sd
    rand = torch.randn(d_f.shape, generator=g).to(args.device)
    rand = rand / rand.norm() * d_f.norm()
    for a in args.alphas:
        r, _ = play(model, sae, args.levels, args.n, args.device, "inject", f, a)
        rows.append(r)
        c, _ = play(model, sae, args.levels, args.n, args.device, "inject", f, a, direction=rand)
        c["mode"] = "inject-random-dir"
        rows.append(c)
    for r in rows:
        print(json.dumps(r))
    if args.json:
        args.json.write_text(json.dumps(dict(feature=f, rows=rows), indent=1))


if __name__ == "__main__":
    main()
