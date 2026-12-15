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
def causal_component_ablations(model, n=256, init_ticks=16, ticks=8):
    print(f"\n=== 1. Causal Component Ablations on hard/002 (n={n}, {init_ticks}:{ticks}) ===", flush=True)
    env = SokobanEnv(n, max_steps=200)
    env.end_on_deadlock(True)
    env.load_levels(HARD_FILE)

    def run_with_hook(mode):
        ids = np.arange(n, dtype=np.int32)
        env.reset(ids, ids)
        state = None
        first = np.ones(n, bool)
        done = np.zeros(n, bool)
        won = np.zeros(n, bool)
        dead = np.zeros(n, bool)
        blk = model.block
        for step in range(200):
            alive = np.flatnonzero(~done)
            if len(alive) == 0: break
            o = torch.from_numpy(env.obs[alive].copy()).to(DEV)
            planes, board, bh, bw = model._encode(o)
            B, S, D = board.shape
            R = model.registers
            fresh = model.init_state(B, S, board.device, board.dtype)
            if state is None:
                h = fresh
            else:
                idx_t = torch.as_tensor(alive, device=DEV)
                h = state.index_select(0, idx_t)
                if first[alive].any():
                    h = torch.where(torch.as_tensor(first[alive], device=DEV)[:, None, None], fresh, h)
            t_cnt = init_ticks if first[alive].all() else ticks
            bias = blk.attention_bias(bh, bw, board.device, board.dtype)
            if mode == "no_s2r_r2s":
                bias = bias.clone()
                bias[:, :, :S, S:] = -1e4
                bias[:, :, S:, :S] = -1e4
            for _ in range(t_cnt):
                sp = h[:, :S] + board
                if mode == "zero_dw":
                    sp2 = sp
                else:
                    sp_n = blk.norm_dw(sp).transpose(1, 2).reshape(B, D, bh, bw)
                    sp2 = sp + blk.alpha_dw * blk.dw(sp_n).reshape(B, D, S).transpose(1, 2)
                rg_in = torch.zeros_like(h[:, S:]) if mode == "zero_reg_every_tick" else h[:, S:]
                u = torch.cat((sp2, rg_in), dim=1)
                if mode == "zero_attn":
                    u2 = u
                else:
                    qkv = blk.qkv(blk.norm_attn(u)).view(B, S + R, 3, blk.heads, blk.head_dim)
                    q, k_t, v = qkv.unbind(dim=2)
                    q, k_t = blk.q_norm(q), blk.k_norm(k_t)
                    attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_t.transpose(1, 2), v.transpose(1, 2), attn_mask=bias).transpose(1, 2)
                    if mode.startswith("zero_head_"):
                        hi = int(mode.split("_")[-1])
                        attn[:, :, hi, :] = 0.0
                    u2 = u + blk.alpha_attn * blk.proj(attn.reshape(B, S + R, D))
                if mode == "zero_ffn":
                    u3 = u2
                else:
                    u3 = u2 + blk.alpha_ffn * blk.w_down(F.relu(blk.w_up(blk.norm_ffn(u2))).square())
                u_norm = blk.norm_out(u3)
                g = torch.sigmoid(blk.gate(u_norm))
                h = h + g * (u_norm - h)
                if mode == "zero_reg_every_tick":
                    h[:, S:] = 0.0
                elif mode == "collapse_reg_to_mean":
                    h[:, S:] = h[:, S:].mean(dim=1, keepdim=True).expand_as(h[:, S:])
            if mode == "zero_reg_readout":
                h_ro = h.clone(); h_ro[:, S:] = 0.0
                logits, _ = model._readout(h_ro, planes)
            else:
                logits, _ = model._readout(h, planes)
            if state is None:
                state = h
            else:
                idx_t = torch.as_tensor(alive, device=DEV)
                state.index_copy_(0, idx_t, h)
            act = np.zeros(n, dtype=np.uint8)
            act[alive] = logits.argmax(-1).cpu().numpy().astype(np.uint8)
            env.step(act)
            first[:] = False
            newly = (~done) & env.done.astype(bool)
            if newly.any():
                won[newly] = env.solved[newly].astype(bool)
                dead[newly] = env.deadlocked[newly].astype(bool) & (~won[newly])
                done |= newly
        return won.mean(), dead.mean(), ((~won) & (~dead)).mean()

    for mode in ["baseline", "collapse_reg_to_mean", "zero_reg_readout", "no_s2r_r2s", "zero_reg_every_tick",
                 "zero_head_0", "zero_head_1", "zero_head_2", "zero_head_3",
                 "zero_dw", "zero_attn", "zero_ffn"]:
        w, d, to = run_with_hook(mode)
        print(f"  {mode:22s}: win={w:.3f} | dead={d:.3f} | to={to:.3f}", flush=True)

@torch.no_grad()
def planning_probes(m_loop, m_drc, n=512):
    print(f"\n=== 2. Future-Plan Linear Probes on hard/002 (n={n} boards, matched 64d vs 192d) ===", flush=True)
    def collect_won(model, is_loop, init_ticks, ticks):
        env = SokobanEnv(n, max_steps=200)
        env.end_on_deadlock(True)
        env.load_levels(HARD_FILE)
        ids = np.arange(n, dtype=np.int32)
        env.reset(ids, ids)
        state = None
        first = np.ones(n, bool)
        alive = np.ones(n, bool)
        obs_l, act_l, push_l, st_l, alive_l = [], [], [], [], []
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
            for t in range(0, L, 2):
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
                np.array(ys_fut_push_any), np.array(ys_fut_push_dir), np.array(ys_fut_visit10), np.array(gs))

    w_l, Xl, bn_l, gn_l, fpa_l, fpd_l, fv_l, gl = collect_won(m_loop, True, 16, 8)
    w_d, Xd, bn_d, gn_d, fpa_d, fpd_d, fv_d, gd = collect_won(m_drc, False, 8, 4)
    print(f"  Collected won floor-cell states: loop={len(Xl)} ({w_l.sum()} games), drc={len(Xd)} ({w_d.sum()} games)", flush=True)

    # Also test on SHARED won games (same exact boards!) so difficulty doesn't confound the probe!
    shared_ids = set(np.flatnonzero(w_l & w_d).tolist())
    print(f"  Shared won games: {len(shared_ids)}", flush=True)

    def eval_probes(name, X, bn, gn, fpa, fpd, fv, g, shared_only=False):
        if shared_only:
            m = np.array([gi in shared_ids for gi in g])
            X, bn, gn, fpa, fpd, fv, g = X[m], bn[m], gn[m], fpa[m], fpd[m], fv[m], g[m]
        no_box = (bn == 0)
        auc_box = fit_logreg_auc(X, bn, g)
        auc_fpa_nobox = fit_logreg_auc(X[no_box], fpa[no_box], g[no_box])
        dir_aucs = [fit_logreg_auc(X[no_box], (fpd[no_box] == d).astype(int), g[no_box]) for d in range(4)]
        auc_fv = fit_logreg_auc(X, fv, g)
        print(f"  {name:26s} | curr_box={auc_box:.3f} | fut_visit10={auc_fv:.3f} | fut_push_any(no_box)={auc_fpa_nobox:.3f} | fut_push_dir(no_box)={np.mean(dir_aucs):.3f}", flush=True)

    print("  -- All won games --")
    eval_probes("loop64 h (64d)", Xl, bn_l, gn_l, fpa_l, fpd_l, fv_l, gl)
    eval_probes("DRC L0 h0,c0 (64d)", Xd[:, 0:64], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)
    eval_probes("DRC L1 h1,c1 (64d)", Xd[:, 64:128], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)
    eval_probes("DRC L2 h2,c2 (64d)", Xd[:, 128:192], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)
    eval_probes("DRC ALL (192d)", Xd, bn_d, gn_d, fpa_d, fpd_d, fv_d, gd)

    print("  -- Shared won games only (apples-to-apples boards) --")
    eval_probes("loop64 h (64d)", Xl, bn_l, gn_l, fpa_l, fpd_l, fv_l, gl, shared_only=True)
    eval_probes("DRC L0 h0,c0 (64d)", Xd[:, 0:64], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)
    eval_probes("DRC L1 h1,c1 (64d)", Xd[:, 64:128], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)
    eval_probes("DRC L2 h2,c2 (64d)", Xd[:, 128:192], bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)
    eval_probes("DRC ALL (192d)", Xd, bn_d, gn_d, fpa_d, fpd_d, fv_d, gd, shared_only=True)

    print("\n  Floor-cell activation effective rank across won games:")
    er, d90, d99 = eff_rank_act(torch.from_numpy(Xl[:30000]))
    print(f"    loop64 h (64d)  : eff_rank={er:5.1f}/64  (90%={d90:3d}, 99%={d99:3d})")
    for nm, sl in [("DRC L0 (64d)", slice(0,64)), ("DRC L1 (64d)", slice(64,128)), ("DRC L2 (64d)", slice(128,192)), ("DRC ALL (192d)", slice(0,192))]:
        er, d90, d99 = eff_rank_act(torch.from_numpy(Xd[:30000, sl]))
        D = sl.stop - sl.start
        print(f"    {nm:16s}: eff_rank={er:5.1f}/{D:<3d} (90%={d90:3d}, 99%={d99:3d})")

if __name__ == "__main__":
    print(f"Using device: {DEV}", flush=True)
    t0 = time.time()
    m_t8, _, _ = load_loop("weights/loop/medium-8tick/model.pt", DEV)
    drc, _, _  = load_drc("weights/drc/medium/model.pt", DEV)
    causal_component_ablations(m_t8, n=256, init_ticks=16, ticks=8)
    planning_probes(m_t8, drc, n=512)
    print(f"\nTotal elapsed: {time.time()-t0:.1f}s")
