"""Phase 4 & 5: Collect per-cell D4-DRC activations, train Matryoshka TopK SAE, analyze features
(concepts, lost-state, solvable-loop, fatal-jump, D4-irrep decoder anatomy, D4-orbit pairing),
and run causal steering on MPS.
"""
import argparse
import html
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/d4drc_interp"))

from d4drc.group import D4_INV, D4_MUL
from d4drc.model import load_d4drc
from phase2_anatomy import find_pnr
from phase3_weights_and_live import build_d4_irrep_basis
from soko.env import SokobanEnv


def score_auc(score, y):
    y = np.asarray(y, dtype=bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return None
    x = torch.as_tensor(score, dtype=torch.float64)
    n = len(x)
    ar = torch.arange(1, n + 1, dtype=torch.float64)
    o1 = torch.argsort(x, stable=True)
    r1 = torch.empty(n, dtype=torch.float64); r1[o1] = ar
    o2 = torch.argsort(torch.flip(x, [0]), stable=True)
    r2 = torch.empty(n, dtype=torch.float64); r2[o2] = ar
    r = 0.5 * (r1 + torch.flip(r2, [0]))
    return float((r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def batch_auc_gpu(M, y, device):
    """Exact rank AUC for every column of M [N, F] against binary y [N], using tie-averaged ranks on GPU/CPU."""
    y_np = np.asarray(y, dtype=bool)
    npos, nneg = int(y_np.sum()), int((~y_np).sum())
    if not npos or not nneg:
        return np.full(M.shape[1], 0.5, dtype=np.float64)
    # Process in column chunks on GPU using stable argsort; add tiny jitter? No, exact Mann-Whitney via
    # tie-handling or scipy.stats.rankdata? Even faster: tie-aware rank via forward+backward sort on GPU!
    # Forward sort gives min-rank for ties; sorting -x and reversing gives max-rank; average is exact mid-rank!
    y_t = torch.as_tensor(y_np, device=device)
    out = np.full(M.shape[1], 0.5, dtype=np.float64)
    N = M.shape[0]
    chunk = 256
    for s in range(0, M.shape[1], chunk):
        e = min(s + chunk, M.shape[1])
        X = torch.as_tensor(M[:, s:e], dtype=torch.float32, device=device)  # [N, C]
        # Only compute on non-constant columns
        # Exact tie-averaged rank: sort ascending (gives tie order A) and sort ascending on reversed rows -> average!
        # Actually, sort with stable=False on X and -X:
        # Rank_asc: count of elements strictly less + rank within tie.
        # In ascending sort of X: tie block [a..b] gets positions a..b.
        # In descending sort of X (i.e. ascending of -X), reversing indices: tie block gets N-1-b .. N-1-a.
        # Wait: exact mid-rank is simpler: sort ascending -> order1; sort reversed rows ascending -> order2!
        # Let's verify: if row i and j tie (i < j), stable sort on X puts i before j; stable sort on X flipped puts j before i.
        # Their sum of positions is exact 2 * midrank!
        ord1 = torch.argsort(X, dim=0, stable=True)
        rk1 = torch.empty_like(ord1, dtype=torch.float32)
        ar = torch.arange(1, N + 1, device=device, dtype=torch.float32)[:, None].expand_as(ord1)
        rk1.scatter_(0, ord1, ar)

        X_rev = torch.flip(X, [0])
        ord2 = torch.argsort(X_rev, dim=0, stable=True)
        rk2_rev = torch.empty_like(ord2, dtype=torch.float32)
        rk2_rev.scatter_(0, ord2, ar)
        rk2 = torch.flip(rk2_rev, [0])

        rk = 0.5 * (rk1 + rk2)
        spos = rk[y_t].sum(0).double()
        aucs = (spos - npos * (npos + 1) / 2.0) / (npos * nneg)
        out[s:e] = aucs.cpu().numpy()
    return out

DIRN = "UDLR"
ARROW = "↑↓←→"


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
        return self.decode(self.encode(self.normalize(x))) * self.sd + self.mu

    @torch.no_grad()
    def renorm(self):
        self.W_d.data /= self.W_d.data.norm(dim=1, keepdim=True)


def load_sae(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    c = saved["config"]
    sd = saved["state"]
    sae = SAE(c["d"], c["m"], c["k"], c["prefixes"], sd["mu"], sd["sd"])
    sae.load_state_dict(sd)
    return sae.to(device).eval(), saved.get("report", {})


def square_labels(boards, final, actions):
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
                nxt_p[p1] = actions[t]
        approach[t] = nxt_a
        push[t] = nxt_p
    return approach, push


@torch.inference_mode()
def play_collect(model, path, start, n, device, max_steps):
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    levels = env.load_levels(path)
    assert len(levels) >= start + n
    env.reset(np.arange(n), np.arange(start, start + n))
    state, alive = None, np.ones(n, bool)
    obs, acts, vals, topp, states, entering = [], [], [], [], [], []
    final = np.zeros((n, 10, 10), np.uint8)
    while alive.any():
        o = env.obs.copy()
        logits, value, state = model(torch.tensor(o, device=device), state)
        a = logits.argmax(1).cpu().numpy()
        s = torch.cat([x.float().flatten(2) for x in state], 1).half().cpu().numpy()
        obs.append(o); acts.append(a); vals.append(value.cpu().numpy())
        topp.append(logits.softmax(1).amax(1).cpu().numpy())
        states.append(s); entering.append(alive.copy())
        env.step(a)
        ended = alive & env.done.astype(bool)
        final[ended] = env.obs[ended]
        alive &= ~ended
    won = env.solved.astype(bool).copy()
    return [np.stack(x, 1) for x in (obs, acts, vals, topp, states, entering)] + [final, won]


def cmd_collect(args):
    t0 = time.time()
    model, _, it = load_d4drc(args.checkpoint, args.device)
    model.init_ticks = args.init_ticks
    model.ticks = args.ticks
    print(f"Collect: {args.checkpoint} iter={it} ticks={model.init_ticks}:{model.ticks}", flush=True)
    X, V = [], {k: [] for k in ("game", "step", "row", "cell", "flags", "approach", "push")}
    S = {k: [] for k in ("game", "step", "action", "value", "top_p", "lost")}
    games = {k: [] for k in ("source", "level", "won", "pnr", "length")}
    g0, cache = 0, {}
    for src, (path, total) in enumerate(zip(args.levels, args.n)):
        wins = 0
        for start in range(0, total, args.chunk):
            n = min(args.chunk, total - start)
            obs, acts, vals, topp, states, alive, final, won = play_collect(
                model, path, start, n, args.device, args.max_steps)
            wins += int(won.sum())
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
        print(f"  {path}: n={total} won={wins/total:.3f} vecs={sum(len(x) for x in X):,} ({time.time()-t0:.1f}s)", flush=True)
        g0 += total

    out = dict(X=np.concatenate(X).astype(np.float16))
    out.update({f"v_{k}": np.concatenate(v) for k, v in V.items()})
    out.update({f"s_{k}": np.array(v) for k, v in S.items()})
    out.update({f"g_{k}": np.array(v) for k, v in games.items()})
    out["sources"] = np.array(args.levels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"Saved {args.out}: X {out['X'].shape} ({out['X'].nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def eval_fvu(sae, X, device, width=48, n=200_000, seed=0):
    idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    x = torch.tensor(X[np.sort(idx)], dtype=torch.float32, device=device)
    xn = sae.normalize(x)
    z = sae.encode(xn)
    out = {}
    for p in sae.prefixes:
        r = sae.decode(z, p)
        out[p] = float((xn - r).square().sum() / (xn - xn.mean(0)).square().sum())
    raw = sae.decode(z) * sae.sd + sae.mu
    parts = {}
    stride = 2 * width
    for li in range(sae.d // stride):
        for j, name in enumerate(("h", "c")):
            s = slice(li * stride + j * width, li * stride + j * width + width)
            parts[f"L{li}{name}"] = float((x[:, s] - raw[:, s]).square().sum() / (x[:, s] - x[:, s].mean(0)).square().sum())
    return out, parts, float((z > 0).float().sum(1).mean())


@torch.inference_mode()
def splice_eval(model, sae, levels, n, device, mode, max_steps=200):
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(levels)
    env.reset(np.arange(n), np.arange(n))
    state, alive = None, np.ones(n, bool)
    L, W = model.layers, model.width
    while alive.any():
        obs = torch.tensor(env.obs, device=device)
        logits, _, state = model(obs, state)
        if mode != "none":
            flat = torch.cat([x.float().flatten(2) for x in state], 1)  # [n, 288, 100]
            floor = ((obs.flatten(1) & 1) == 0)
            v = flat.permute(0, 2, 1)[floor]
            r = sae.reconstruct(v) if mode == "sae" else sae.mu.expand_as(v)
            new = flat.permute(0, 2, 1).clone()
            new[floor] = r
            new = new.permute(0, 2, 1).reshape(n, 2 * L, W, 10, 10)
            state = tuple(new[:, j].to(state[j].dtype).contiguous() for j in range(2 * L))
            planes = (obs[..., None] & model.bits).ne(0).permute(0, 3, 1, 2)
            logits, _ = model._readout(state[-2], planes)
        env.step(logits.argmax(1).cpu().numpy())
        alive &= ~env.done.astype(bool)
    won = env.solved.astype(bool)
    return float(won.mean()), won


def cmd_train(args):
    torch.manual_seed(args.seed)
    X = np.asarray(np.load(args.train)["X"])
    print(f"Train SAE: X={X.shape}, m={args.m}, k={args.k}, epochs={args.epochs}", flush=True)
    rng = np.random.default_rng(args.seed)
    sub = X[rng.choice(len(X), min(500_000, len(X)), replace=False)].astype(np.float32)
    mu, sd = sub.mean(0), sub.std(0) + 1e-3
    prefixes = [p for p in args.prefixes if p < args.m] + [args.m]
    sae = SAE(X.shape[1], args.m, args.k, prefixes, mu, sd).to(args.device)
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr, betas=(0.9, 0.999))
    steps = args.epochs * (len(X) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    since = torch.zeros(args.m, device=args.device)
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        perm = rng.permutation(len(X))
        for b in range(len(X) // args.batch):
            ids = np.sort(perm[b * args.batch:(b + 1) * args.batch])
            x = torch.tensor(X[ids], dtype=torch.float32, device=args.device)
            xn = sae.normalize(x)
            pre = sae.pre(xn)
            top = pre.topk(sae.k, dim=-1)
            z = torch.zeros_like(pre).scatter_(-1, top.indices, top.values.relu())
            var = (xn - xn.mean(0)).square().sum(1).mean()
            loss = 0
            for p in sae.prefixes:
                loss = loss + (xn - sae.decode(z, p)).square().sum(1).mean() / var
            loss = loss / len(sae.prefixes)
            fired = torch.zeros(args.m, device=args.device, dtype=torch.bool)
            fired[top.indices[top.values > 0].unique()] = True
            since = torch.where(fired, torch.zeros_like(since), since + 1)
            dead = since > args.dead_after
            aux = torch.zeros((), device=args.device)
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
            with torch.no_grad():
                g = sae.W_d.grad
                g -= (g * sae.W_d).sum(1, keepdim=True) * sae.W_d
            opt.step(); sched.step(); sae.renorm()
            step += 1
            if step % args.log_every == 0:
                print(f"  ep {ep} step {step}/{steps} loss {loss.item():.4f} aux {aux.item():.3f} "
                      f"dead {int(dead.sum())} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
    del X
    Xe = np.asarray(np.load(args.eval)["X"])
    model, _, _ = load_d4drc(args.checkpoint, args.device)
    model.init_ticks = args.init_ticks
    model.ticks = args.ticks
    pref, parts, l0 = eval_fvu(sae, Xe, args.device, width=model.width)
    with torch.inference_mode():
        z = sae.encode(sae.normalize(torch.tensor(Xe[:300_000], dtype=torch.float32, device=args.device)))
        alive_frac = float((z > 0).any(0).float().mean())
    splice = {m: splice_eval(model, sae, args.splice_levels, args.splice_n, args.device, m)[0]
              for m in ("none", "sae", "mean")}
    report = dict(m=args.m, k=args.k, prefixes=sae.prefixes, epochs=args.epochs, l0=l0,
                  fvu_by_prefix=pref, fvu_raw_by_component=parts, alive_features_eval=alive_frac,
                  splice_win_rate=splice)
    print(json.dumps(report, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=sae.state_dict(), config=dict(d=sae.d, m=args.m, k=args.k, prefixes=sae.prefixes),
                    report=report), args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))


@torch.inference_mode()
def encode_all(sae, X, device, batch=65536):
    idx = np.empty((len(X), sae.k), np.int16)
    val = np.empty((len(X), sae.k), np.float16)
    for s in range(0, len(X), batch):
        x = torch.tensor(np.asarray(X[s:s + batch]), dtype=torch.float32, device=device)
        top = sae.pre(sae.normalize(x)).topk(sae.k, dim=-1)
        idx[s:s + batch] = top.indices.cpu().numpy()
        val[s:s + batch] = top.values.relu().cpu().numpy()
    return idx, val


def decoder_anatomy(sae, f_idx, B_d4, width=48):
    """Break down a feature's decoder direction (in normalized space) by layer/h-c and D4 irreps."""
    w = sae.W_d[f_idx].detach().cpu().numpy()  # [288]
    G = width // 8
    w_blocks = w.reshape(3, 2, G, 8)  # [layer, h/c, group, ori]
    tot = float((w ** 2).sum()) + 1e-12
    by_comp = {}
    for li in range(3):
        for pi, pn in enumerate(("h", "c")):
            by_comp[f"L{li}{pn}"] = float((w_blocks[li, pi] ** 2).sum() / tot)
    # D4 irrep breakdown aggregated across all (layer, h/c, group)
    proj = np.einsum("ij,abgj->abgi", B_d4, w_blocks)
    by_irrep = {
        "A1_inv": float((proj[..., 0] ** 2).sum() / tot),
        "A2_chiral": float((proj[..., 1] ** 2).sum() / tot),
        "B1B2_axis": float((proj[..., 2:4] ** 2).sum() / tot),
        "E_dir": float((proj[..., 4:6] ** 2).sum() / tot),
        "E2_odddir": float((proj[..., 6:8] ** 2).sum() / tot),
    }
    return dict(by_component=by_comp, by_irrep=by_irrep)


def cmd_analyze(args):
    out_dir = args.out or args.sae.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    sae, train_report = load_sae(args.sae, args.device)
    m = sae.m
    width = sae.d // 6
    G = width // 8
    B_d4 = build_d4_irrep_basis()

    d = np.load(args.data)
    X = d["X"]
    idx, val = encode_all(sae, X, args.device)
    n = len(idx)
    print(f"Analyze: encoded {n:,} vectors, d={sae.d}, m={m}, k={sae.k}", flush=True)
    active = val > 0
    freq = np.bincount(idx[active].astype(np.int64), minlength=m) / n

    # Check global D4-irrep distribution across ALL alive decoder vectors
    W_all = sae.W_d.detach().cpu().numpy().reshape(m, 3, 2, G, 8)
    alive_mask = freq > 1e-5
    proj_all = np.einsum("ij,mabgj->mabgi", B_d4, W_all[alive_mask])
    e_inv = (proj_all[..., 0] ** 2).sum((1, 2, 3))
    e_dir = (proj_all[..., 4:6] ** 2).sum((1, 2, 3, 4))
    e_tot = (W_all[alive_mask] ** 2).sum((1, 2, 3, 4)) + 1e-12
    # Check D4-orbit symmetry of dictionary: for each feature, rotate its decoder by rot90 (g=1) and find max cosine in dict!
    W_flat = W_all.reshape(m, -1)
    # Applying D4 element g=1 (rot90 CCW) permutes ori h -> D4_MUL[D4_INV[1], h]
    perm_rot90 = D4_MUL[D4_INV[1]]
    W_rot = W_all[:, :, :, :, perm_rot90].reshape(m, -1)
    # Cosine matrix [m, m] on MPS
    W_t = torch.tensor(W_flat, device=args.device)
    Wr_t = torch.tensor(W_rot, device=args.device)
    cos_rot = (Wr_t @ W_t.T).amax(dim=1).cpu().numpy()
    self_rot = (W_flat * W_rot).sum(1)

    report = dict(
        sae=str(args.sae), train_report=train_report, n_vectors=n,
        freq=dict(dead=int((freq == 0).sum()), lt_1e4=int((freq < 1e-4).sum()),
                  median=float(np.median(freq)), max=float(freq.max())),
        dictionary_d4_geometry=dict(
            alive_count=int(alive_mask.sum()),
            mean_A1_inv_frac=float((e_inv / e_tot).mean()),
            mean_E_dir_frac=float((e_dir / e_tot).mean()),
            frac_nearly_invariant_gt80pct=float(((e_inv / e_tot) > 0.8).mean()),
            mean_best_rot90_partner_cos=float(cos_rot[alive_mask].mean()),
            frac_with_rot90_partner_gt0_9=float((cos_rot[alive_mask] > 0.9).mean()),
            mean_self_rot90_cos=float(self_rot[alive_mask].mean()),
        ),
    )

    # 1. Concept matching
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(n, min(args.auc_sample, n), replace=False))
    Xs = np.asarray(X[samp]).astype(np.float32)
    Zs = np.zeros((len(samp), m), np.float32)
    np.put_along_axis(Zs, idx[samp].astype(np.int64), val[samp].astype(np.float32), axis=1)

    fl, ap, pu = d["v_flags"], d["v_approach"], d["v_push"]
    box, goal, player = (fl & 4) > 0, (fl & 2) > 0, (fl & 8) > 0
    C = {
        "player": player, "box_off_goal": box & ~goal, "box_on_goal": box & goal,
        "empty_goal": goal & ~box & ~player, "empty_floor": ~goal & ~box & ~player,
        "agent_will_enter": ap >= 0, "box_will_be_pushed_off": pu >= 0,
        "future_box_path(no box now)": (pu >= 0) & ~box,
    }
    for k in range(4):
        C[f"agent_enters_{DIRN[k]}"] = ap == k
        C[f"box_pushed_{DIRN[k]}"] = pu == k
        C[f"future_box_path_{DIRN[k]}(no box now)"] = (pu == k) & ~box

    concept_rows = {}
    for name, y in C.items():
        npos = int(y.sum())
        if npos < 50:
            continue
        tp = np.bincount(idx[active & y[:, None]].astype(np.int64), minlength=m)
        nact = freq * n
        prec = np.where(nact > 0, tp / np.maximum(nact, 1), 0)
        rec = tp / npos
        f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
        best = np.argsort(-f1)[:3]
        ys = y[samp]
        feat_auc = {int(f): score_auc(Zs[:, f], ys) for f in best}
        ch_auc = batch_auc_gpu(Xs, ys, args.device)
        ch_auc = [max(float(a), 1.0 - float(a)) for a in ch_auc]
        jbest = int(np.argmax(ch_auc))
        stride = 2 * width
        layer, part, ch = jbest // stride, "hc"[(jbest % stride) // width], jbest % width
        grp, ori = ch // 8, ch % 8
        concept_rows[name] = dict(
            base_rate=float(y.mean()),
            top_features=[dict(f=int(f), f1=float(f1[f]), precision=float(prec[f]), recall=float(rec[f]),
                               auc=feat_auc[int(f)], anatomy=decoder_anatomy(sae, int(f), B_d4, width)) for f in best],
            best_raw_channel=dict(dim=jbest, name=f"L{layer}{part}[g{grp}.o{ori}]", auc=float(ch_auc[jbest])),
        )
    report["concepts"] = concept_rows

    # 2. Per-move aggregation: max and mean over floor cells
    rows = d["v_row"].astype(np.int64)
    n_moves = len(d["s_game"])
    flat_max = torch.zeros(n_moves * m)
    tgt = torch.as_tensor((rows[:, None] * m + idx.astype(np.int64)).ravel())
    flat_max.scatter_reduce_(0, tgt, torch.as_tensor(val.astype(np.float32).ravel()), reduce="amax")
    M = flat_max.view(n_moves, m).numpy()
    del flat_max, tgt

    lost, game, step = d["s_lost"], d["s_game"], d["s_step"]
    g_won, g_pnr = d["g_won"], d["g_pnr"]
    irrev_games = np.flatnonzero((~g_won) & (g_pnr >= 0))
    loop_games = np.flatnonzero((~g_won) & (g_pnr < 0))
    won_games = np.flatnonzero(g_won)

    # 2a. Lost features within irreversible failures (pre-PNR vs post-PNR)
    in_irrev = np.isin(game, irrev_games)
    valid = in_irrev & (lost >= 0)
    y_lost = lost[valid] == 1
    Mi = M[valid]
    lost_auc = batch_auc_gpu(Mi, y_lost, args.device)
    order_lost = np.argsort(-np.abs(lost_auc - 0.5))[:15]
    # Spearman corr with value
    v_all = d["s_value"]
    v_rk = torch.as_tensor(v_all, dtype=torch.float64).argsort().argsort().numpy().astype(np.float64)
    v_rk -= v_rk.mean()
    v_sd = np.linalg.norm(v_rk) + 1e-12

    def spearman_with_val(col):
        r = torch.as_tensor(col, dtype=torch.float64).argsort().argsort().numpy().astype(np.float64)
        r -= r.mean()
        return float(np.dot(r, v_rk) / ((np.linalg.norm(r) + 1e-12) * v_sd))

    won_mask_m = np.isin(game, won_games)
    loop_mask_m = np.isin(game, loop_games)
    post_pnr_mask_m = in_irrev & (lost == 1)

    report["lost_features_within_failures"] = [
        dict(
            f=int(f), auc=float(lost_auc[f]), freq=float(freq[f]),
            spearman_v=spearman_with_val(M[:, f]),
            mean_won=float(M[won_mask_m, f].mean()) if won_mask_m.any() else 0.0,
            mean_loop=float(M[loop_mask_m, f].mean()) if loop_mask_m.any() else 0.0,
            mean_post_pnr=float(M[post_pnr_mask_m, f].mean()) if post_pnr_mask_m.any() else 0.0,
            anatomy=decoder_anatomy(sae, int(f), B_d4, width),
        )
        for f in order_lost
    ]

    # 2b. Solvable-loop features! (Loop games vs Won games, on steps >= 15 so both are mid-game)
    wl_mask = (won_mask_m | loop_mask_m) & (step >= 10)
    if loop_mask_m.any():
        y_loop = loop_mask_m[wl_mask]
        Mwl = M[wl_mask]
        loop_auc = batch_auc_gpu(Mwl, y_loop, args.device)
        order_loop = np.argsort(-np.abs(loop_auc - 0.5))[:15]
        report["loop_vs_won_features"] = [
            dict(
                f=int(f), auc=float(loop_auc[f]), freq=float(freq[f]),
                spearman_v=spearman_with_val(M[:, f]),
                mean_won=float(M[won_mask_m, f].mean()),
                mean_loop=float(M[loop_mask_m, f].mean()),
                mean_post_pnr=float(M[post_pnr_mask_m, f].mean()) if post_pnr_mask_m.any() else 0.0,
                anatomy=decoder_anatomy(sae, int(f), B_d4, width),
            )
            for f in order_loop
        ]

    # 2c. Linear probe on all SAE features for lost (heldout games)
    if len(irrev_games) >= 4:
        test_games = set(rng.choice(irrev_games, len(irrev_games) // 4, replace=False).tolist())
        gv = game[valid]
        te = np.array([g in test_games for g in gv])
        x = torch.tensor(np.log1p(Mi))
        w = torch.zeros(m, requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.02)
        yt = torch.tensor(y_lost, dtype=torch.float32)
        for _ in range(400):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(x[~te] @ w + b, yt[~te]) + 1e-3 * w.abs().sum()
            loss.backward(); opt.step()
        with torch.no_grad():
            s = (x[te] @ w + b).numpy()
        report["lost_probe_on_features_auc_heldout_games"] = score_auc(s, y_lost[te])

    # 3. Fatal-move jump vs ordinary pushes in won games
    row_of = {(int(g), int(t)): r for r, (g, t) in enumerate(zip(game, step))}
    jumps = []
    for g in irrev_games:
        p = int(g_pnr[g])
        if (g, p) in row_of and (g, p - 1) in row_of:
            jumps.append(M[row_of[(g, p)]] - M[row_of[(g, p - 1)]])
    jumps = np.array(jumps)
    won_set = set(won_games.tolist())
    push_rows = [r for r in range(1, n_moves) if game[r] in won_set and game[r - 1] == game[r] and step[r] == step[r - 1] + 1]
    push_rows = np.array(push_rows)
    box_hash = np.zeros(n_moves, np.int64)
    np.add.at(box_hash, rows, ((d["v_flags"] & 4) > 0) * (d["v_cell"].astype(np.int64) + 1) ** 2)
    push_rows = push_rows[box_hash[push_rows] != box_hash[push_rows - 1]]
    if len(jumps) > 0 and len(push_rows) > 0:
        ordinary = M[push_rows] - M[push_rows - 1]
        diff = jumps.mean(0) - ordinary.mean(0)
        pooled_sd = np.sqrt(0.5 * (jumps.var(0) + ordinary.var(0))) + 1e-6
        eff = diff / pooled_sd
        order_f = np.argsort(-np.abs(eff))[:10]
        report["fatal_move_features"] = [
            dict(f=int(f), effect_size=float(eff[f]), fatal_mean_jump=float(jumps.mean(0)[f]),
                 push_mean_jump=float(ordinary.mean(0)[f]), anatomy=decoder_anatomy(sae, int(f), B_d4, width))
            for f in order_f
        ]
        report["n_fatal"], report["n_ordinary_pushes"] = len(jumps), len(push_rows)

    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(f"Saved {out_dir / 'report.json'}", flush=True)
    # Print crisp summary
    print("Dict D4 geometry:", json.dumps(report["dictionary_d4_geometry"], indent=1))
    print("Top lost features:", [(r["f"], round(r["auc"], 3), round(r["spearman_v"], 3), round(r["mean_won"], 2),
                                  round(r["mean_loop"], 2), round(r["mean_post_pnr"], 2))
                                 for r in report["lost_features_within_failures"][:6]])
    if "loop_vs_won_features" in report:
        print("Top loop features:", [(r["f"], round(r["auc"], 3), round(r["spearman_v"], 3), round(r["mean_won"], 2),
                                      round(r["mean_loop"], 2), round(r["mean_post_pnr"], 2))
                                     for r in report["loop_vs_won_features"][:6]])


@torch.inference_mode()
def steer_play(model, sae, levels, n, device, mode, f, alpha=0.0, direction=None, max_steps=200):
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(levels)
    env.reset(np.arange(n), np.arange(n))
    L, W = model.layers, model.width
    d_raw = (sae.W_d[f] * sae.sd) if direction is None else direction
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
        flat = torch.cat([x.float().flatten(2) for x in state], 1)
        cells = flat.permute(0, 2, 1)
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
            state = tuple(new[:, j].to(state[j].dtype).contiguous() for j in range(2 * L))
            planes = (obs[..., None] & model.bits).ne(0).permute(0, 3, 1, 2)
            logits, _ = model._readout(state[-2], planes)
        env.step(logits.argmax(1).cpu().numpy())
        alive &= ~env.done.astype(bool)
    won = env.solved.astype(bool); dead = env.deadlocked.astype(bool) & ~won
    return dict(mode=mode, alpha=alpha, won=float(won.mean()), deadlock=float(dead.mean()),
                timeout=float((~won & ~dead).mean()), revisit_frac=float(revisits.sum() / moves.sum()),
                mean_len=float(moves.mean()), mean_feature_act=float(np.mean(f_trace))), won


def cmd_steer(args):
    sae, _ = load_sae(args.sae, args.device)
    model, _, _ = load_d4drc(args.checkpoint, args.device)
    model.init_ticks = args.init_ticks
    model.ticks = args.ticks
    f = args.feature
    rows = []
    base, won0 = steer_play(model, sae, args.levels, args.n, args.device, "none", f)
    rows.append(base)
    sup, won1 = steer_play(model, sae, args.levels, args.n, args.device, "suppress", f)
    sup["gained"], sup["lost"] = int((won1 & ~won0).sum()), int((won0 & ~won1).sum())
    rows.append(sup)
    g = torch.Generator().manual_seed(0)
    d_f = sae.W_d[f] * sae.sd
    rand = torch.randn(d_f.shape, generator=g).to(args.device)
    rand = rand / rand.norm() * d_f.norm()
    for a in args.alphas:
        r, w_inj = steer_play(model, sae, args.levels, args.n, args.device, "inject", f, a)
        r["gained"], r["lost"] = int((w_inj & ~won0).sum()), int((won0 & ~w_inj).sum())
        rows.append(r)
        c, _ = steer_play(model, sae, args.levels, args.n, args.device, "inject", f, a, direction=rand)
        c["mode"] = "inject-random-dir"
        rows.append(c)
    for r in rows:
        print(json.dumps(r), flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(dict(feature=f, rows=rows), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    c = sub.add_parser("collect")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("--levels", nargs="+", required=True)
    c.add_argument("--n", nargs="+", type=int, required=True)
    c.add_argument("--init-ticks", type=int, default=8)
    c.add_argument("--ticks", type=int, default=4)
    c.add_argument("--stride", type=int, default=1)
    c.add_argument("--chunk", type=int, default=250)
    c.add_argument("--max-steps", type=int, default=200)
    c.add_argument("--max-states", type=int, default=2_000_000)
    c.add_argument("--device", default=dev_def)
    c.add_argument("--out", type=Path, required=True)

    t = sub.add_parser("train")
    t.add_argument("--train", type=Path, required=True)
    t.add_argument("--eval", type=Path, required=True)
    t.add_argument("--checkpoint", type=Path, required=True)
    t.add_argument("--init-ticks", type=int, default=8)
    t.add_argument("--ticks", type=int, default=4)
    t.add_argument("--splice-levels", default=str(ROOT / "data/boxoban-levels/hard/002.txt"))
    t.add_argument("--splice-n", type=int, default=500)
    t.add_argument("--m", type=int, default=2048)
    t.add_argument("--k", type=int, default=16)
    t.add_argument("--prefixes", type=int, nargs="+", default=[32, 128, 512])
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--dead-after", type=int, default=1000)
    t.add_argument("--aux-k", type=int, default=64)
    t.add_argument("--aux-coef", type=float, default=1 / 32)
    t.add_argument("--log-every", type=int, default=500)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=dev_def)
    t.add_argument("--out", type=Path, required=True)

    a = sub.add_parser("analyze")
    a.add_argument("sae", type=Path)
    a.add_argument("data", type=Path)
    a.add_argument("--auc-sample", type=int, default=150_000)
    a.add_argument("--device", default=dev_def)
    a.add_argument("--out", type=Path)

    s = sub.add_parser("steer")
    s.add_argument("sae", type=Path)
    s.add_argument("--feature", type=int, required=True)
    s.add_argument("--alphas", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--init-ticks", type=int, default=8)
    s.add_argument("--ticks", type=int, default=4)
    s.add_argument("--levels", default=str(ROOT / "data/boxoban-levels/hard/002.txt"))
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--device", default=dev_def)
    s.add_argument("--json", type=Path)

    args = ap.parse_args()
    {"collect": cmd_collect, "train": cmd_train, "analyze": cmd_analyze, "steer": cmd_steer}[args.cmd](args)


if __name__ == "__main__":
    main()
