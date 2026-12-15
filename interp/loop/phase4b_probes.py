import sys, time, math, torch
import numpy as np
from torch.nn import functional as F
sys.path.insert(0, "/Users/boop/code/ml/sokoban")
from loop.model import load_loop
from drc.model import load_drc
from soko.env import SokobanEnv

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
HARD_FILE = "data/boxoban-levels/hard/002.txt"

def eff_rank_act(X):
    X = X.float().cpu()
    X = X - X.mean(0, keepdim=True)
    s = torch.linalg.svdvals(X)
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    h = -(p * p.clamp_min(1e-12).log()).sum().item()
    cum = torch.cumsum(p, 0)
    d90 = int((cum < 0.90).sum().item()) + 1
    d99 = int((cum < 0.99).sum().item()) + 1
    return math.exp(h), d90, d99

def auc_score(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(len(s))
    npos = int((y > 0).sum())
    if npos == 0 or npos == len(y): return float("nan")
    return float((ranks[y > 0].sum() - npos * (npos - 1) / 2) / (npos * (len(y) - npos)))

def fit_logreg_auc(X, y, groups, seed=0, epochs=200):
    rng = np.random.default_rng(seed)
    eps = np.unique(groups)
    test_eps = set(rng.choice(eps, max(1, len(eps) // 4), replace=False).tolist())
    test = np.array([g in test_eps for g in groups])
    xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    tr_mask = torch.as_tensor(~test, device=DEV)
    te_mask = torch.as_tensor(test, device=DEV)
    mu, sd = xt[tr_mask].mean(0), xt[tr_mask].std(0) + 1e-4
    xt = (xt - mu) / sd
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    w = torch.zeros(xt.shape[1], device=DEV, requires_grad=True)
    b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    pos = yt[tr_mask].mean().clamp(1e-4, 1 - 1e-4)
    weight = torch.where(yt[tr_mask] > 0, 0.5 / pos, 0.5 / (1 - pos))
    x_tr, y_tr = xt[tr_mask], yt[tr_mask]
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x_tr @ w + b, y_tr, weight=weight)
        (loss + 1e-3 * w.square().sum()).backward()
        opt.step()
    with torch.no_grad():
        sc = (xt[te_mask] @ w + b).cpu().numpy()
    return auc_score(y[test], sc)

@torch.no_grad()
def collect_won(model, is_loop, n, init_ticks, ticks):
    env = SokobanEnv(n, max_steps=200)
    env.end_on_deadlock(True)
    env.load_levels(HARD_FILE)
    ids = np.arange(n, dtype=np.int32)
    env.reset(ids, ids)
    state = None
    first = np.ones(n, bool)
    alive = np.ones(n, bool)
    obs_l, act_l, push_l, st_l, alive_l = [], [], [], [], []
    # Also save t=0 tick-by-tick states for move 0!
    obs0 = env.obs.copy()
    tick_states = {}
    if is_loop:
        planes, board, bh, bw = model._encode(torch.from_numpy(obs0).to(DEV))
        h = model.init_state(n, 100, DEV, board.dtype)
        bias = model.block.attention_bias(bh, bw, DEV, board.dtype)
        for k in range(1, 17):
            h = model.block(h, board, bh, bw, bias)
            if k in (1, 2, 4, 8, 12, 16):
                tick_states[k] = h[:, :100].float().cpu().numpy().astype(np.float16)
    else:
        planes = (torch.from_numpy(obs0).to(DEV)[..., None] & model.bits).ne(0).permute(0, 3, 1, 2)
        board = model.encoder(planes.float())
        st0 = (torch.zeros_like(board),) * (2 * model.layers)
        for k in range(1, 9):
            st0 = model.think(board, st0, 1)
            if k in (1, 2, 4, 8):
                cat = torch.cat([x.float().flatten(2).transpose(1, 2) for x in st0], -1)
                tick_states[k] = cat.cpu().numpy().astype(np.float16)

    for t in range(200):
        if not alive.any(): break
        o = env.obs.copy()
        logits, _, state = model(torch.from_numpy(o).to(DEV), state, first, ticks=ticks, init_ticks=init_ticks)
        first[:] = False
        act = logits.argmax(-1).cpu().numpy().astype(np.uint8)
        obs_l.append(o); act_l.append(act); alive_l.append(alive.copy())
        if is_loop:
            st_l.append(state[:, :100].float().cpu().numpy().astype(np.float16))
        else:
            cat = torch.cat([x.float().flatten(2).transpose(1, 2) for x in state], -1)
            st_l.append(cat.cpu().numpy().astype(np.float16))
        env.step(act)
        push_l.append(env.pushed.astype(bool).copy())
        alive &= ~env.done.astype(bool)
    won = env.solved.astype(bool).copy()
    obs_arr = np.stack(obs_l, 1)
    act_arr = np.stack(act_l, 1)
    push_arr = np.stack(push_l, 1)
    st_arr = np.stack(st_l, 1)
    al_arr = np.stack(alive_l, 1)

    DR = [-1, 1, 0, 0]; DC = [0, 0, -1, 1]
    Xs, ys_box_now, ys_goal_now = [], [], []
    ys_fut_push_any, ys_fut_push_dir, ys_fut_visit10 = [], [], []
    gs = []
    # Also t=0 floor labels for tick progression
    t0_mask_cells = []  # (i, c, box_now, fut_push_any, fut_push_dir)
    for i in np.flatnonzero(won):
        L = int(al_arr[i].sum())
        boards = obs_arr[i, :L].reshape(L, 100)
        push_cell = np.full(L, -1, dtype=np.int32)
        push_dir = np.full(L, -1, dtype=np.int32)
        player_cell = np.argmax((boards & 8) != 0, axis=1)
        for t in range(L):
            if push_arr[i, t]:
                pc = player_cell[t]
                a = act_arr[i, t]
                bc = (pc // 10 + DR[a]) * 10 + (pc % 10 + DC[a])
                push_cell[t] = bc
                push_dir[t] = a
        next_pdir = np.full((L, 100), -1, dtype=np.int8)
        cur = np.full(100, -1, dtype=np.int8)
        for t in range(L - 1, -1, -1):
            if push_cell[t] >= 0:
                cur[push_cell[t]] = push_dir[t]
            next_pdir[t] = cur
        # t=0 cells (no box currently)
        b0 = boards[0]
        for c in np.flatnonzero((b0 & 1) == 0):
            if not (b0[c] & 4):
                t0_mask_cells.append((int(i), int(c), 1 if next_pdir[0, c] >= 0 else 0, int(next_pdir[0, c])))
        for t in range(0, L, 3):
            b = boards[t]
            floor = np.flatnonzero((b & 1) == 0)
            fut_pl = set(player_cell[t+1:min(L, t+11)].tolist())
            for c in floor:
                Xs.append(st_arr[i, t, c])
                ys_box_now.append(1 if (b[c] & 4) else 0)
                ys_goal_now.append(1 if (b[c] & 2) else 0)
                ys_fut_push_any.append(1 if next_pdir[t, c] >= 0 else 0)
                ys_fut_push_dir.append(int(next_pdir[t, c]))
                ys_fut_visit10.append(1 if c in fut_pl else 0)
                gs.append(int(i))
    return (won, np.array(Xs, dtype=np.float32), np.array(ys_box_now), np.array(ys_goal_now),
            np.array(ys_fut_push_any), np.array(ys_fut_push_dir), np.array(ys_fut_visit10), np.array(gs),
            tick_states, t0_mask_cells)

if __name__ == "__main__":
    t0 = time.time()
    print(f"Using device: {DEV}", flush=True)
    m_t8, _, _ = load_loop("weights/loop/medium-8tick/model.pt", DEV)
    drc, _, _  = load_drc("weights/drc/medium/model.pt", DEV)

    w_l, Xl, bn_l, gn_l, fpa_l, fpd_l, fv_l, gl, ts_l, t0_l = collect_won(m_t8, True, 512, 16, 8)
    w_d, Xd, bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, ts_d, t0_d = collect_won(drc, False, 512, 8, 4)
    print(f"Collected won floor-cell states: loop={len(Xl)} ({w_l.sum()} games), drc={len(Xd)} ({w_d.sum()} games)", flush=True)
    shared_ids = set(np.flatnonzero(w_l & w_d).tolist())
    print(f"Shared won games: {len(shared_ids)}", flush=True)

    def eval_probes(name, X, bn, gn, fpa, fpd, fv, g, shared_only=False):
        if shared_only:
            m = np.array([gi in shared_ids for gi in g])
            X, bn, gn, fpa, fpd, fv, g = X[m], bn[m], gn[m], fpa[m], fpd[m], fv[m], g[m]
        no_box = (bn == 0)
        auc_box = fit_logreg_auc(X, bn, g)
        auc_fpa_nobox = fit_logreg_auc(X[no_box], fpa[no_box], g[no_box])
        dir_aucs = [fit_logreg_auc(X[no_box], (fpd[no_box] == d).astype(int), g[no_box]) for d in range(4)]
        auc_fv = fit_logreg_auc(X, fv, g)
        print(f"  {name:24s} | curr_box={auc_box:.3f} | fut_visit10={auc_fv:.3f} | fut_push_any(no_box)={auc_fpa_nobox:.3f} | fut_push_dir(no_box)={np.mean(dir_aucs):.3f} ({[round(a,3) for a in dir_aucs]})", flush=True)

    print("\n-- All won games --")
    eval_probes("loop64 h (64d)", Xl, bn_l, gn_l, fpa_l, fpd_l, fv_l, gl)
    eval_probes("DRC L0 h0,c0 (64d)", Xd[:, 0:64], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)
    eval_probes("DRC L1 h1,c1 (64d)", Xd[:, 64:128], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)
    eval_probes("DRC L2 h2,c2 (64d)", Xd[:, 128:192], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)
    eval_probes("DRC ALL (192d)", Xd, bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)

    print("\n-- Shared won games only (exact same 140 boards) --")
    eval_probes("loop64 h (64d)", Xl, bn_l, gn_l, fpa_l, fpd_l, fv_l, gl, shared_only=True)
    eval_probes("DRC L0 h0,c0 (64d)", Xd[:, 0:64], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)
    eval_probes("DRC L1 h1,c1 (64d)", Xd[:, 64:128], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)
    eval_probes("DRC L2 h2,c2 (64d)", Xd[:, 128:192], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)
    eval_probes("DRC ALL (192d)", Xd, bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)

    print("\n-- Plan formation over initial ticks at move t=0 (no-box floor cells, won games) --")
    ii = np.array([x[0] for x in t0_l]); cc = np.array([x[1] for x in t0_l])
    ya = np.array([x[2] for x in t0_l]); yd = np.array([x[3] for x in t0_l])
    for k, arr in sorted(ts_l.items()):
        Xk = arr[ii, cc].astype(np.float32)
        aa = fit_logreg_auc(Xk, ya, ii)
        ad = np.mean([fit_logreg_auc(Xk, (yd == d).astype(int), ii) for d in range(4)])
        print(f"  loop64 tick {k:2d} (64d): fut_push_any(no_box)={aa:.3f} | fut_push_dir(no_box)={ad:.3f}", flush=True)

    ii = np.array([x[0] for x in t0_d]); cc = np.array([x[1] for x in t0_d])
    ya = np.array([x[2] for x in t0_d]); yd = np.array([x[3] for x in t0_d])
    for k, arr in sorted(ts_d.items()):
        Xk_all = arr[ii, cc].astype(np.float32)
        Xk_l2  = Xk_all[:, 128:192]
        aa_l2 = fit_logreg_auc(Xk_l2, ya, ii)
        ad_l2 = np.mean([fit_logreg_auc(Xk_l2, (yd == d).astype(int), ii) for d in range(4)])
        aa_all = fit_logreg_auc(Xk_all, ya, ii)
        ad_all = np.mean([fit_logreg_auc(Xk_all, (yd == d).astype(int), ii) for d in range(4)])
        print(f"  DRC    tick {k:2d}: L2(64d) any={aa_l2:.3f} dir={ad_l2:.3f} | ALL(192d) any={aa_all:.3f} dir={ad_all:.3f}", flush=True)

    print("\n-- Floor-cell activation effective rank across won games --")
    er, d90, d99 = eff_rank_act(torch.from_numpy(Xl[:40000]))
    print(f"  loop64 h (64d)  : eff_rank={er:5.1f}/64  (90%={d90:3d}, 99%={d99:3d})")
    for nm, sl in [("DRC L0 (64d)", slice(0,64)), ("DRC L1 (64d)", slice(64,128)), ("DRC L2 (64d)", slice(128,192)), ("DRC ALL (192d)", slice(0,192))]:
        er, d90, d99 = eff_rank_act(torch.from_numpy(Xd[:40000, sl]))
        D = sl.stop - sl.start
        print(f"  {nm:16s}: eff_rank={er:5.1f}/{D:<3d} (90%={d90:3d}, 99%={d99:3d})")
    print(f"\nElapsed: {time.time()-t0:.1f}s")
