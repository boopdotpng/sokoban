"""Train a Matryoshka TopK sparse autoencoder on per-cell DRC state and test it in the loop.

Input: per-cell vectors from sae_collect.py (h and c of every layer; 192 dims).
SAE: x_hat = TopK(W_e (x - b) + b_e) W_d + b, with
  * TopK sparsity (k active features per vector), as in Gao et al. 2024;
  * Matryoshka loss: reconstruct from each nested prefix of the dictionary, so early features
    are coarse and general, later ones refine (Bussmann et al. 2025; Nabeshima 2025);
  * AuxK loss on dead features (Gao et al.) to keep the dictionary alive.

Reports reconstruction quality (fraction of variance unexplained) and the real test:
the win rate when the model's per-cell state is replaced by the SAE reconstruction at every move.

    python interp/sae_train.py --train runs/interp/sae/train.npz \
        --eval runs/interp/sae/eval.npz --out runs/interp/sae/m2048-k16.pt
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soko.env import SokobanEnv
from drc.model import load_drc, pool


class SAE(nn.Module):
    def __init__(self, d, m, k, prefixes, mu, sd):
        super().__init__()
        self.d, self.m, self.k, self.prefixes = d, m, k, list(prefixes)
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        w = torch.randn(m, d)
        w = w / w.norm(dim=1, keepdim=True)
        self.W_d = nn.Parameter(w.clone())          # [m, d], unit rows
        self.W_e = nn.Parameter(w.T.clone() * 0.5)  # [d, m]
        self.b_e = nn.Parameter(torch.zeros(m))
        self.b_d = nn.Parameter(torch.zeros(d))

    def normalize(self, x):
        return (x - self.mu) / self.sd

    def pre(self, xn):
        return (xn - self.b_d) @ self.W_e + self.b_e

    def encode(self, xn, k=None):
        z = self.pre(xn)
        top = z.topk(k or self.k, dim=-1)
        return torch.zeros_like(z).scatter_(-1, top.indices, top.values.relu())

    def decode(self, z, upto=None):
        if upto is None:
            return z @ self.W_d + self.b_d
        return z[:, :upto] @ self.W_d[:upto] + self.b_d

    def reconstruct(self, x):
        """Raw space in, raw space out."""
        return self.decode(self.encode(self.normalize(x))) * self.sd + self.mu

    @torch.no_grad()
    def renorm(self):
        self.W_d.data /= self.W_d.data.norm(dim=1, keepdim=True)


def load(path):
    d = np.load(path)
    return d, d["X"]


@torch.no_grad()
def fvu(sae, X, device, n=200_000, seed=0):
    idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    x = torch.tensor(X[np.sort(idx)], dtype=torch.float32, device=device)
    xn = sae.normalize(x)
    z = sae.encode(xn)
    out = {}
    for p in sae.prefixes:
        r = sae.decode(z, p)
        out[p] = float((xn - r).square().sum() / (xn - xn.mean(0)).square().sum())
    # Per-component FVU in raw space for the full dictionary.
    raw = sae.decode(z) * sae.sd + sae.mu
    parts = {}
    for li in range(sae.d // 64):
        for j, name in enumerate(("h", "c")):
            s = slice(li * 64 + j * 32, li * 64 + j * 32 + 32)
            parts[f"L{li}{name}"] = float((x[:, s] - raw[:, s]).square().sum() / (x[:, s] - x[:, s].mean(0)).square().sum())
    return out, parts, float((z > 0).float().sum(1).mean())


def train(args, X, device):
    rng = np.random.default_rng(args.seed)
    sub = X[rng.choice(len(X), min(500_000, len(X)), replace=False)].astype(np.float32)
    mu, sd = sub.mean(0), sub.std(0) + 1e-3
    prefixes = [p for p in args.prefixes if p < args.m] + [args.m]
    sae = SAE(X.shape[1], args.m, args.k, prefixes, mu, sd).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr, betas=(0.9, 0.999))
    steps = args.epochs * (len(X) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    since = torch.zeros(args.m, device=device)
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        perm = rng.permutation(len(X))
        for b in range(len(X) // args.batch):
            ids = np.sort(perm[b * args.batch:(b + 1) * args.batch])
            x = torch.tensor(X[ids], dtype=torch.float32, device=device)
            xn = sae.normalize(x)
            pre = sae.pre(xn)
            top = pre.topk(sae.k, dim=-1)
            z = torch.zeros_like(pre).scatter_(-1, top.indices, top.values.relu())
            var = (xn - xn.mean(0)).square().sum(1).mean()
            loss = 0
            for p in sae.prefixes:
                loss = loss + (xn - sae.decode(z, p)).square().sum(1).mean() / var
            loss = loss / len(sae.prefixes)
            # AuxK: let dead features explain the residual of the full reconstruction.
            fired = torch.zeros(args.m, device=device, dtype=torch.bool)
            fired[top.indices[top.values > 0].unique()] = True
            since = torch.where(fired, torch.zeros_like(since), since + 1)
            dead = since > args.dead_after
            aux = torch.zeros((), device=device)
            if dead.any():
                resid = (xn - sae.decode(z)).detach()
                masked = pre.masked_fill(~dead, -float("inf"))
                ka = min(args.aux_k, int(dead.sum()))
                at = masked.topk(ka, dim=-1)
                za = torch.zeros_like(pre).scatter_(-1, at.indices, at.values.relu())
                aux = (resid - za @ sae.W_d).square().sum(1).mean() / resid.square().sum(1).mean().clamp_min(1e-6)
                loss = loss + args.aux_coef * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Remove the gradient component parallel to each decoder row (keeps unit norm stable).
            with torch.no_grad():
                g = sae.W_d.grad
                g -= (g * sae.W_d).sum(1, keepdim=True) * sae.W_d
            opt.step(); sched.step(); sae.renorm()
            step += 1
            if step % args.log_every == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} aux {aux.item():.3f} "
                      f"dead {int(dead.sum())} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
    return sae


@torch.inference_mode()
def splice_eval(model, sae, levels, n, device, mode, max_steps=200, seed=0):
    """Greedy play where, at every move, per-cell state at non-wall cells is replaced.
    mode: 'none' | 'sae' | 'mean' (dataset mean: how much damage a crude ablation does)."""
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(levels)
    env.reset(np.arange(n), np.arange(n))
    state, alive = None, np.ones(n, bool)
    L = model.layers
    while alive.any():
        obs = torch.tensor(env.obs, device=device)
        logits, _, state = model(obs, state)
        if mode != "none":
            flat = torch.cat([x.float().flatten(2) for x in state], 1)  # [n, 192, 100]
            floor = ((obs.flatten(1) & 1) == 0)                          # [n, 100]
            v = flat.permute(0, 2, 1)[floor]                             # [cells, 192]
            r = sae.reconstruct(v) if mode == "sae" else sae.mu.expand_as(v)
            new = flat.permute(0, 2, 1).clone()
            new[floor] = r
            new = new.permute(0, 2, 1).reshape(n, 2 * L, model.width, 10, 10)
            state = tuple(new[:, j].to(state[j].dtype).contiguous(memory_format=torch.channels_last)
                          for j in range(2 * L))
            planes = (obs[..., None] & model.bits).ne(0).permute(0, 3, 1, 2)
            h = state[-2]
            player = (h * planes[:, 3:4]).sum((2, 3))
            logits = model.policy(model.head(torch.cat((player, pool(h)), 1))).float()
        a = logits.argmax(1).cpu().numpy()
        env.step(a)
        alive &= ~env.done.astype(bool)
    won = env.solved.astype(bool)
    return float(won.mean()), won


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=Path("weights/drc/medium/model.pt"))
    ap.add_argument("--splice-levels", default="data/boxoban-levels/hard/002.txt")
    ap.add_argument("--splice-n", type=int, default=1000)
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--prefixes", type=int, nargs="+", default=[32, 128, 512])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dead-after", type=int, default=1000, help="steps without firing")
    ap.add_argument("--aux-k", type=int, default=64)
    ap.add_argument("--aux-coef", type=float, default=1 / 32)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    _, X = load(args.train)
    print(f"train vectors {X.shape}", flush=True)
    X = np.asarray(X)  # into RAM
    sae = train(args, X, args.device)
    del X
    _, Xe = load(args.eval)
    pref, parts, l0 = fvu(sae, np.asarray(Xe), args.device)
    with torch.inference_mode():
        z = sae.encode(sae.normalize(torch.tensor(np.asarray(Xe[:300_000]), dtype=torch.float32, device=args.device)))
        alive_frac = float((z > 0).any(0).float().mean())
    model, _, _ = load_drc(args.checkpoint, args.device)
    splice = {m: splice_eval(model, sae, args.splice_levels, args.splice_n, args.device, m)[0]
              for m in ("none", "sae", "mean")}
    report = dict(m=args.m, k=args.k, prefixes=sae.prefixes, epochs=args.epochs, l0=l0,
                  fvu_by_prefix=pref, fvu_raw_by_component=parts, alive_features_eval=alive_frac,
                  splice_win_rate=splice)
    print(json.dumps(report, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=sae.state_dict(), config=dict(d=sae.d, m=args.m, k=args.k, prefixes=sae.prefixes),
                    report=report), args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
