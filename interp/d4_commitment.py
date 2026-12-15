"""Diagnose where D4 orientation commitment happens and whether t=0 state predicts winning plans.

Two diagnostics on a DRC checkpoint (default: weights/drc/medium/model.pt on hard/002.txt):
  1. Commitment timing & prefix forcing:
     - Run all 8 D4 symmetries greedily; find "rescueable" boards (sym=0 fails, >=1 other sym wins).
     - Measure first action divergence t_div, first push divergence, and compare to exact PNR (if
       anatomy JSON is supplied).
     - Force prefixes of the shortest winning orientation's trajectory on the canonical model:
       from t=0 (k=1,2,4,8,12,16,24,32), right at the fork (t_div+1,+2,+4,+8, with and without
       memory reset at release), and through the p-th box push (p=1,2,3,4).
  2. t=0 orientation predictability (4-fold CV split by board):
     - Extract t=0 value, entropy, top-p, pooled states across L0/L1/L2 (+ SAE f6 if available)
       for all (board, sym) pairs.
     - Evaluate heuristics (value, entropy, f6) and learned linear/MLP binary probes + within-board
       rankers on overall AUC, within-mixed-board AUC, and held-out top-1 / top-2 D4 solve rate.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from soko.env import SokobanEnv
from drc.model import INVERSE, augment, load_drc, pool


def rank_auc(scores, labels):
    y = np.asarray(labels, dtype=bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return None
    s = np.asarray(scores, dtype=np.float64)
    # Break ties deterministically via average ranks.
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # Handle exact ties by averaging rank.
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i + 1
        while j < len(sv) and sv[j] == sv[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def within_board_auc(scores_8, won_8):
    """Average pairwise win > loss ranking accuracy across mixed boards (1..7 wins)."""
    aucs = []
    for s, w in zip(scores_8, won_8):
        if 0 < w.sum() < len(w):
            aucs.append(rank_auc(s, w))
    return float(np.mean(aucs)) if aucs else None


def quant(xs):
    if not len(xs):
        return None
    a = np.asarray(xs, dtype=np.float64)
    return dict(n=len(a), mean=float(a.mean()), p10=float(np.percentile(a, 10)),
                p25=float(np.percentile(a, 25)), median=float(np.percentile(a, 50)),
                p75=float(np.percentile(a, 75)), p90=float(np.percentile(a, 90)))


@torch.inference_mode()
def rollout_sym(model, levels_path, n, sym, device, max_steps=200, sae=None, sae_f=6):
    """Greedy rollout of all n boards under D4 symmetry `sym`, returning canonical actions + t=0 features."""
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(levels_path)
    env.reset(np.arange(n), np.arange(n))
    sym_arr = np.full(n, sym, dtype=np.uint8)
    inv = INVERSE[sym]

    state = None
    alive = np.ones(n, dtype=bool)
    actions = np.full((n, max_steps), -1, dtype=np.int8)
    pushed = np.zeros((n, max_steps), dtype=bool)
    push_ids = np.full((n, max_steps), -1, dtype=np.int32)  # 4*box_cell + dir in canonical coords

    v0 = np.zeros(n, dtype=np.float32)
    ent0 = np.zeros(n, dtype=np.float32)
    topp0 = np.zeros(n, dtype=np.float32)
    feat0 = None
    f6_mean0 = np.zeros(n, dtype=np.float32)
    f6_max0 = np.zeros(n, dtype=np.float32)

    t = 0
    while alive.any() and t < max_steps:
        live_idx = np.flatnonzero(alive)
        obs_raw = env.obs[live_idx]
        obs_aug = augment(obs_raw, sym_arr[:len(live_idx)])
        obs_t = torch.as_tensor(obs_aug, device=device)
        if state is None:
            logits, val, state = model(obs_t, None)
            p = logits.softmax(-1)
            lp = logits.log_softmax(-1)
            v0 = val.cpu().numpy()
            ent0 = -(p * lp).sum(-1).cpu().numpy()
            topp0 = p.amax(-1).cpu().numpy()
            planes = (obs_t[..., None] & model.bits).ne(0).permute(0, 3, 1, 2)
            player_h2 = (state[-2].float() * planes[:, 3:4]).sum((2, 3))
            pooled = [pool(x.float()) for x in state] + [player_h2]
            feat0 = torch.cat(pooled, dim=1).cpu().numpy()  # [n, 416]
            if sae is not None:
                flat = torch.cat([x.float().flatten(2) for x in state], 1).permute(0, 2, 1)  # [n, 100, 192]
                floor = ((obs_t.flatten(1) & 1) == 0)
                z = sae.encode(sae.normalize(flat[floor]))
                a = z[:, sae_f].cpu().numpy()
                floor_np = floor.cpu().numpy()
                pos = 0
                for i in range(n):
                    cnt = int(floor_np[i].sum())
                    seg = a[pos:pos + cnt]
                    f6_mean0[i] = float(seg.mean()) if cnt else 0.0
                    f6_max0[i] = float(seg.max()) if cnt else 0.0
                    pos += cnt
        else:
            sub_state = tuple(x.index_select(0, torch.as_tensor(live_idx, device=device)) for x in state)
            logits, _, sub_out = model(obs_t, sub_state)
            # Copy updated state back into full-batch tensors
            idx_t = torch.as_tensor(live_idx, device=device)
            state = tuple(x.index_copy(0, idx_t, y) for x, y in zip(state, sub_out))

        a_aug = logits.argmax(-1).cpu().numpy()
        a_orig = inv[a_aug]
        full_a = np.zeros(n, dtype=np.uint8)
        full_a[live_idx] = a_orig
        actions[live_idx, t] = a_orig
        env.step(full_a)
        p_now = env.pushed[live_idx].astype(bool)
        pushed[live_idx, t] = p_now
        if p_now.any():
            li_p = live_idx[p_now]
            push_ids[li_p, t] = 4 * env.player[li_p] + a_orig[p_now]
        alive &= ~env.done.astype(bool)
        t += 1

    won = env.solved.astype(bool).copy()
    dead = (env.deadlocked.astype(bool) & ~won).copy()
    steps = env.steps.astype(np.int32).copy()
    return dict(won=won, dead=dead, steps=steps, actions=actions, pushed=pushed, push_ids=push_ids,
                v0=v0, ent0=ent0, topp0=topp0, feat0=feat0, f6_mean0=f6_mean0, f6_max0=f6_max0)


@torch.inference_mode()
def force_prefix_eval(model, levels_path, board_ids, win_actions, force_until, device,
                      max_steps=200, reset_at_release=False):
    """Run canonical sym=0 on `board_ids`, forcing `win_actions[i, t]` for t < force_until[i]."""
    m = len(board_ids)
    env = SokobanEnv(m, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(levels_path)
    env.reset(np.arange(m), np.asarray(board_ids, dtype=np.int64))
    state = None
    alive = np.ones(m, dtype=bool)
    t = 0
    while alive.any() and t < max_steps:
        live_idx = np.flatnonzero(alive)
        obs_t = torch.as_tensor(env.obs[live_idx], device=device)
        if state is None:
            logits, _, state = model(obs_t, None)
        else:
            if reset_at_release:
                # Boards whose forced prefix just ended get a fresh zero state + init_ticks!
                just_rel = (force_until[live_idx] == t) & (force_until[live_idx] > 0)
            else:
                just_rel = np.zeros(len(live_idx), dtype=bool)
            idx_t = torch.as_tensor(live_idx, device=device)
            sub_state = tuple(x.index_select(0, idx_t) for x in state)
            if just_rel.any():
                logits, _, sub_out = model(obs_t, sub_state, first=just_rel)
            else:
                logits, _, sub_out = model(obs_t, sub_state)
            state = tuple(x.index_copy(0, idx_t, y) for x, y in zip(state, sub_out))

        act = logits.argmax(-1).cpu().numpy()
        for j, i in enumerate(live_idx):
            if t < force_until[i] and win_actions[i, t] >= 0:
                act[j] = win_actions[i, t]
        full_a = np.zeros(m, dtype=np.uint8)
        full_a[live_idx] = act
        env.step(full_a)
        alive &= ~env.done.astype(bool)
        t += 1

    won = env.solved.astype(bool).copy()
    dead = (env.deadlocked.astype(bool) & ~won).copy()
    return won, dead, env.steps.astype(np.int32).copy()


def fit_binary_probe(X, y, folds, mlp=False, wd=1e-2, epochs=250, lr=1e-2, seed=0):
    """X: [N, 8, D], y: [N, 8] binary. 4-fold CV split by board index."""
    N, S, D = X.shape
    preds = np.zeros((N, S), dtype=np.float32)
    for fold in range(4):
        te = (folds == fold)
        tr = ~te
        Xtr = torch.tensor(X[tr].reshape(-1, D), dtype=torch.float32)
        ytr = torch.tensor(y[tr].reshape(-1), dtype=torch.float32)
        Xte = torch.tensor(X[te].reshape(-1, D), dtype=torch.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        torch.manual_seed(seed + fold)
        if mlp:
            net = nn.Sequential(nn.Linear(D, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))
        else:
            net = nn.Linear(D, 1)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(Xtr).squeeze(-1), ytr)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            preds[te] = net(Xte).squeeze(-1).numpy().reshape(-1, S)
    return preds


def fit_within_board_ranker(X, y, folds, mlp=False, wd=3e-2, epochs=300, lr=1e-2, seed=0):
    """Listwise ranking loss across the 8 orientations of each mixed board (board-centered features)."""
    N, S, D = X.shape
    # Subtract per-board mean across the 8 orientations so the model focuses purely on relative cues.
    Xc = X - X.mean(axis=1, keepdims=True)
    preds = np.zeros((N, S), dtype=np.float32)
    mixed = (y.sum(1) > 0) & (y.sum(1) < S)
    for fold in range(4):
        te = (folds == fold)
        tr = (~te) & mixed
        Xtr = torch.tensor(Xc[tr], dtype=torch.float32)  # [B, 8, D]
        ytr = torch.tensor(y[tr], dtype=torch.float32)   # [B, 8]
        Xte = torch.tensor(Xc[te], dtype=torch.float32)
        sd = Xtr.reshape(-1, D).std(0) + 1e-4
        Xtr = Xtr / sd
        Xte = Xte / sd
        tgt = ytr / ytr.sum(1, keepdim=True)
        torch.manual_seed(seed + fold)
        if mlp:
            net = nn.Sequential(nn.Linear(D, 64), nn.SiLU(), nn.Dropout(0.25), nn.Linear(64, 1))
        else:
            net = nn.Linear(D, 1)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad()
            logits = net(Xtr).squeeze(-1)  # [B, 8]
            logp = logits.log_softmax(-1)
            loss = -(tgt * logp).sum(-1).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            preds[te] = net(Xte).squeeze(-1).numpy()
    return preds


def eval_selector(scores_8, won_8):
    top1 = won_8[np.arange(len(won_8)), scores_8.argmax(1)].mean()
    top2_idx = np.argsort(-scores_8, axis=1)[:, :2]
    top2 = np.take_along_axis(won_8, top2_idx, axis=1).any(1).mean()
    return dict(
        overall_auc=rank_auc(scores_8.ravel(), won_8.ravel()),
        within_mixed_auc=within_board_auc(scores_8, won_8),
        top1_solve=float(top1),
        top2_solve=float(top2),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("weights/drc/medium/model.pt"))
    ap.add_argument("--levels", default="data/boxoban-levels/hard/002.txt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--anatomy", type=Path, default=Path("results/interp/anatomy-8-4.json"))
    ap.add_argument("--sae", type=Path, default=Path("runs/interp/sae/m2048-k16.pt"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json", type=Path, default=Path("results/interp/d4-commitment.json"))
    args = ap.parse_args()

    t0 = time.time()
    model, saved_args, it = load_drc(args.checkpoint, args.device)
    sae = None
    if args.sae.exists():
        from sae_analyze import load_sae
        sae, _ = load_sae(args.sae, args.device)
    print(f"Loaded {args.checkpoint} (iter={it}, ticks={model.init_ticks}:{model.ticks}, device={args.device})", flush=True)

    # 1. Run all 8 D4 symmetries
    runs = []
    for sym in range(8):
        ts = time.time()
        r = rollout_sym(model, args.levels, args.n, sym, args.device, sae=sae, sae_f=6)
        runs.append(r)
        print(f"  sym={sym}: won={r['won'].mean():.3f} dead={r['dead'].mean():.3f} ({time.time()-ts:.1f}s)", flush=True)

    won_8 = np.stack([r["won"] for r in runs], axis=1)      # [n, 8]
    dead_8 = np.stack([r["dead"] for r in runs], axis=1)
    steps_8 = np.stack([r["steps"] for r in runs], axis=1)
    v0_8 = np.stack([r["v0"] for r in runs], axis=1)
    ent0_8 = np.stack([r["ent0"] for r in runs], axis=1)
    topp0_8 = np.stack([r["topp0"] for r in runs], axis=1)
    feat0_8 = np.stack([r["feat0"] for r in runs], axis=1)  # [n, 8, 416]
    f6m_8 = np.stack([r["f6_mean0"] for r in runs], axis=1)
    f6x_8 = np.stack([r["f6_max0"] for r in runs], axis=1)

    d4_any = won_8.any(1)
    n_wins_per_board = won_8.sum(1)
    mixed_mask = (n_wins_per_board > 0) & (n_wins_per_board < 8)
    rescue_ids = np.flatnonzero((~won_8[:, 0]) & d4_any)
    print(f"\nCanonical={won_8[:,0].mean():.3f}, MeanSym={won_8.mean():.3f}, D4-8x={d4_any.mean():.3f}, "
          f"Mixed={int(mixed_mask.sum())}, Rescueable={len(rescue_ids)}", flush=True)

    # Load anatomy PNR info if available
    pnr_by_board = {}
    if args.anatomy.exists():
        ad = json.loads(args.anatomy.read_text())
        for ep in ad.get("episodes", []):
            pnr_by_board[ep["i"]] = ep

    # 2. Commitment timing on rescueable boards
    win_syms = []
    win_actions = np.full((len(rescue_ids), 200), -1, dtype=np.int8)
    t_divs, first_push_same, push_div_idxs = [], [], []
    div_before_fatal, div_at_fatal, div_after_fatal = 0, 0, 0
    t_div_irrev, t_div_loop = [], []
    push_steps_win = []  # list of arrays of step indices where win_sym pushes a box

    for idx_r, b in enumerate(rescue_ids):
        # Pick shortest winning orientation
        ws = [s for s in range(1, 8) if won_8[b, s]]
        best_s = min(ws, key=lambda s: int(steps_8[b, s]))
        win_syms.append(best_s)
        a0 = runs[0]["actions"][b]
        aw = runs[best_s]["actions"][b]
        win_actions[idx_r] = aw
        T0, Tw = int(steps_8[b, 0]), int(steps_8[b, best_s])
        # First action disagreement
        td = min(T0, Tw)
        for t in range(min(T0, Tw)):
            if a0[t] != aw[t]:
                td = t
                break
        t_divs.append(td)
        # First push comparison (list of push_ids in order)
        p0 = runs[0]["push_ids"][b, :T0]
        p0 = p0[p0 >= 0]
        pw_steps = np.flatnonzero(runs[best_s]["pushed"][b, :Tw])
        pw = runs[best_s]["push_ids"][b, pw_steps]
        push_steps_win.append(pw_steps)
        first_push_same.append(bool(len(p0) > 0 and len(pw) > 0 and p0[0] == pw[0]))
        pdiv = min(len(p0), len(pw))
        for k in range(min(len(p0), len(pw))):
            if p0[k] != pw[k]:
                pdiv = k
                break
        push_div_idxs.append(pdiv)

        if b in pnr_by_board:
            ep = pnr_by_board[b]
            if ep.get("pnr") is not None:
                t_div_irrev.append(td)
                fatal = ep["fatal"]
                if td < fatal:
                    div_before_fatal += 1
                elif td == fatal:
                    div_at_fatal += 1
                else:
                    div_after_fatal += 1
            else:
                t_div_loop.append(td)

    t_divs_arr = np.array(t_divs, dtype=np.int32)
    push_div_arr = np.array(push_div_idxs, dtype=np.int32)

    # 3. Prefix forcing experiments on rescueable boards
    forcing_from_start = {}
    for k in (1, 2, 4, 8, 12, 16, 24, 32):
        fu = np.full(len(rescue_ids), k, dtype=np.int32)
        w, d, _ = force_prefix_eval(model, args.levels, rescue_ids, win_actions, fu, args.device)
        forcing_from_start[str(k)] = dict(rescued=int(w.sum()), frac_of_rescueable=float(w.mean()),
                                          total_solve=float((won_8[:, 0].sum() + w.sum()) / args.n),
                                          deadlock_frac=float(d.mean()))
        print(f"  force first {k:2d} moves: rescued {w.sum():3d}/{len(rescue_ids)} ({100*w.mean():5.1f}%) "
              f"-> overall {100*(won_8[:,0].sum()+w.sum())/args.n:.1f}%", flush=True)

    forcing_at_fork = {}
    for m in (1, 2, 4, 8):
        fu = t_divs_arr + m
        w, d, _ = force_prefix_eval(model, args.levels, rescue_ids, win_actions, fu, args.device,
                                    reset_at_release=False)
        w_rst, d_rst, _ = force_prefix_eval(model, args.levels, rescue_ids, win_actions, fu, args.device,
                                            reset_at_release=True)
        forcing_at_fork[f"t_div+{m}"] = dict(
            keep_mem=dict(rescued=int(w.sum()), frac=float(w.mean()),
                          total_solve=float((won_8[:, 0].sum() + w.sum()) / args.n)),
            reset_mem=dict(rescued=int(w_rst.sum()), frac=float(w_rst.mean()),
                           total_solve=float((won_8[:, 0].sum() + w_rst.sum()) / args.n)),
        )
        print(f"  force through t_div+{m}: keep_mem={w.sum():3d}/{len(rescue_ids)} ({100*w.mean():5.1f}%), "
              f"reset_mem={w_rst.sum():3d}/{len(rescue_ids)} ({100*w_rst.mean():5.1f}%)", flush=True)

    forcing_by_push = {}
    for p in (1, 2, 3, 4):
        fu = np.array([int(ps[p - 1]) + 1 if len(ps) >= p else 200 for ps in push_steps_win], dtype=np.int32)
        w, _, _ = force_prefix_eval(model, args.levels, rescue_ids, win_actions, fu, args.device)
        forcing_by_push[f"push_{p}"] = dict(rescued=int(w.sum()), frac=float(w.mean()),
                                            mean_forced_steps=float(fu.mean()),
                                            total_solve=float((won_8[:, 0].sum() + w.sum()) / args.n))
        print(f"  force through push #{p} (mean {fu.mean():.1f} moves): rescued {w.sum():3d}/{len(rescue_ids)} "
              f"({100*w.mean():5.1f}%) -> overall {100*(won_8[:,0].sum()+w.sum())/args.n:.1f}%", flush=True)

    # 4. Diagnostic 2: t=0 predictability across the 8 D4 orientations (4-fold board-split CV)
    print("\n=== Diagnostic 2: t=0 predictability across D4 orientations ===", flush=True)
    rng = np.random.default_rng(0)
    folds = rng.permutation(args.n) % 4
    y8 = won_8.astype(np.float32)

    # Feature subsets in feat0_8 [n, 8, 416]:
    # [0:64]=L0h, [64:128]=L0c, [128:192]=L1h, [192:256]=L1c, [256:320]=L2h, [320:384]=L2c, [384:416]=player_h2
    X_all = feat0_8
    X_l2 = feat0_8[:, :, 256:]  # 160 dims: L2h, L2c, player_h2
    X_scalars = np.stack([v0_8, ent0_8, topp0_8, f6m_8, f6x_8], axis=-1)

    selectors = {
        "canonical_sym0": dict(top1_solve=float(won_8[:, 0].mean())),
        "mean_random_sym": dict(top1_solve=float(won_8.mean())),
        "oracle_d4_8x": dict(top1_solve=float(d4_any.mean())),
        "heur_max_value": eval_selector(v0_8, won_8),
        "heur_min_entropy": eval_selector(-ent0_8, won_8),
        "heur_max_entropy": eval_selector(ent0_8, won_8),
        "heur_min_f6_mean": eval_selector(-f6m_8, won_8),
        "heur_min_f6_max": eval_selector(-f6x_8, won_8),
        "probe_scalars_lin": eval_selector(fit_binary_probe(X_scalars, y8, folds, mlp=False), won_8),
        "probe_l2_lin": eval_selector(fit_binary_probe(X_l2, y8, folds, mlp=False), won_8),
        "probe_all_lin": eval_selector(fit_binary_probe(X_all, y8, folds, mlp=False), won_8),
        "probe_all_mlp": eval_selector(fit_binary_probe(X_all, y8, folds, mlp=True), won_8),
        "ranker_l2_lin": eval_selector(fit_within_board_ranker(X_l2, y8, folds, mlp=False), won_8),
        "ranker_all_lin": eval_selector(fit_within_board_ranker(X_all, y8, folds, mlp=False), won_8),
        "ranker_all_mlp": eval_selector(fit_within_board_ranker(X_all, y8, folds, mlp=True), won_8),
    }
    for k, v in selectors.items():
        if "within_mixed_auc" in v:
            print(f"  {k:20s}: overall_AUC={v['overall_auc']:.3f}  mixed_AUC={v['within_mixed_auc']:.3f}  "
                  f"top1={100*v['top1_solve']:5.1f}%  top2={100*v['top2_solve']:5.1f}%", flush=True)
        else:
            print(f"  {k:20s}: top1={100*v['top1_solve']:5.1f}%", flush=True)

    summary = dict(
        checkpoint=str(args.checkpoint),
        iter=it,
        levels=args.levels,
        n=args.n,
        ticks=[model.init_ticks, model.ticks],
        elapsed_sec=round(time.time() - t0, 1),
        d4_overview=dict(
            canonical_solve=float(won_8[:, 0].mean()),
            mean_sym_solve=float(won_8.mean()),
            per_sym_solve=[float(won_8[:, s].mean()) for s in range(8)],
            d4_union_solve=float(d4_any.mean()),
            all_8_win=int((n_wins_per_board == 8).sum()),
            all_8_lose=int((n_wins_per_board == 0).sum()),
            mixed_boards=int(mixed_mask.sum()),
            rescueable=int(len(rescue_ids)),
        ),
        divergence=dict(
            t_div_all=quant(t_divs_arr),
            frac_div_at_t0=float((t_divs_arr == 0).mean()),
            frac_div_le_2=float((t_divs_arr <= 2).mean()),
            frac_div_le_5=float((t_divs_arr <= 5).mean()),
            frac_div_le_10=float((t_divs_arr <= 10).mean()),
            t_div_irrev=quant(t_div_irrev),
            t_div_loop=quant(t_div_loop),
            vs_fatal_pnr=dict(before=div_before_fatal, at=div_at_fatal, after=div_after_fatal),
            same_first_push_frac=float(np.mean(first_push_same)),
            push_div_index=quant(push_div_arr),
            frac_div_push0=float((push_div_arr == 0).mean()),
            frac_div_push_le_1=float((push_div_arr <= 1).mean()),
            frac_div_push_le_2=float((push_div_arr <= 2).mean()),
        ),
        forcing_from_start=forcing_from_start,
        forcing_at_fork=forcing_at_fork,
        forcing_by_push=forcing_by_push,
        t0_selectors=selectors,
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=1))
    print(f"\nSaved {args.json} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
