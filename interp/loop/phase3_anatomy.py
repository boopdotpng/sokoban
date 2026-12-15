import sys, time, torch
import numpy as np
sys.path.insert(0, "/Users/boop/code/ml/sokoban")
from loop.model import load_loop
from drc.model import load_drc, pool
from soko.env import SokobanEnv, solve_rows

HARD_FILE = "data/boxoban-levels/hard/002.txt"
GLYPH = {0: " ", 1: "#", 2: ".", 4: "$", 6: "*", 8: "@", 10: "+"}

def rows(board):
    return ["".join(GLYPH[int(x)] for x in r) for r in board]

def solvable(board, cache, max_states=1_500_000):
    k = board.tobytes()
    if k not in cache:
        res = solve_rows(rows(board), max_states)
        cache[k] = res["moves"] if res["status"] == "solved" else (-1 if res["status"] == "unsolvable" else None)
    return cache[k]

def find_pnr(boards, final, cache):
    states = list(boards) + [final]
    sf = solvable(final, cache)
    if sf != -1:
        return None, sf
    lo, hi = 0, len(states) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        s = solvable(states[mid], cache)
        if s == -1:
            hi = mid
        else:
            lo = mid
    return hi, -1

def auc_score(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(len(s))
    npos = int((y > 0).sum())
    if npos == 0 or npos == len(y): return float("nan")
    return float((ranks[y > 0].sum() - npos * (npos - 1) / 2) / (npos * (len(y) - npos)))

def linear_probe_auc(feats, labels, groups, seed=0, epochs=250):
    rng = np.random.default_rng(seed)
    eps = np.unique(groups)
    test_eps = set(rng.choice(eps, max(1, len(eps) // 4), replace=False).tolist())
    test = np.array([g in test_eps for g in groups])
    x = torch.tensor(feats, dtype=torch.float32)
    mu, sd = x[~test].mean(0), x[~test].std(0) + 1e-4
    x = (x - mu) / sd
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    pos = y[~test].mean().clamp(1e-3, 1 - 1e-3)
    weight = torch.where(y[~test] > 0, 0.5 / pos, 0.5 / (1 - pos))
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[~test] @ w + b, y[~test], weight=weight)
        (loss + 1e-3 * w.square().sum()).backward()
        opt.step()
    with torch.no_grad():
        score = (x @ w + b).sigmoid().numpy()
    return auc_score(labels[test], score[test])

@torch.inference_mode()
def rollout_full(model, is_loop, n=256, max_steps=200, init_ticks=None, ticks=None):
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(HARD_FILE)
    ids = np.arange(n, dtype=np.int32)
    env.reset(ids, ids)
    state, alive = None, np.ones(n, bool)
    obs_l, act_l, p_l, v_l, push_l, alive_l = [], [], [], [], [], []
    feat_l, feat_reg_l, feat_sp_l = [], [], []
    final = np.zeros((n, 10, 10), np.uint8)
    first = np.ones(n, bool)
    for t in range(max_steps):
        if not alive.any(): break
        o = env.obs.copy()
        logits, val, state = model(torch.from_numpy(o), state, first, ticks=ticks, init_ticks=init_ticks)
        first[:] = False
        probs = logits.softmax(-1).numpy()
        acts = logits.argmax(-1).numpy().astype(np.uint8)
        if is_loop:
            sp = state[:, :100].float()
            rg = state[:, 100:].float()
            f_sp = torch.cat([sp.amax(1), sp.mean(1)], 1).numpy()
            f_rg = torch.cat([rg.amax(1), rg.mean(1)], 1).numpy()
            f_all = np.concatenate([f_sp, f_rg], 1)
            feat_sp_l.append(f_sp.astype(np.float16))
            feat_reg_l.append(f_rg.astype(np.float16))
            feat_l.append(f_all.astype(np.float16))
        else:
            f_all = torch.cat([pool(x.float()) for x in state], 1).numpy()
            feat_l.append(f_all.astype(np.float16))
        obs_l.append(o); act_l.append(acts); p_l.append(probs); v_l.append(val.numpy()); alive_l.append(alive.copy())
        env.step(acts)
        push_l.append(env.pushed.astype(bool).copy())
        ended = alive & env.done.astype(bool)
        final[ended] = env.obs[ended]
        alive &= ~ended
    won = env.solved.astype(bool).copy()
    dead = env.deadlocked.astype(bool).copy() & ~won
    st = lambda xs: np.stack(xs, 1)
    out = dict(obs=st(obs_l), act=st(act_l), p=st(p_l), v=st(v_l), push=st(push_l),
               alive=st(alive_l), final=final, won=won, dead=dead, feat=st(feat_l))
    if is_loop:
        out["feat_sp"] = st(feat_sp_l)
        out["feat_reg"] = st(feat_reg_l)
    return out

def analyze(label, R, opt_moves, cache):
    n = len(R["won"])
    T = R["alive"].sum(1)
    won, dead = R["won"], R["dead"]
    pnrs = []
    irrev, loops, unk = 0, 0, 0
    dead_irrev, to_irrev = 0, 0
    fatal_step, fatal_push_idx, fatal_conf, won_push_conf = [], [], [], []
    dv_fatal, dv_norm = [], []
    post_len = []
    probe_X, probe_Xsp, probe_Xrg, probe_y, probe_v, probe_g = [], [], [], [], [], []
    revisit_loop, revisit_post = [], []

    for i in range(n):
        L = int(T[i])
        boards = R["obs"][i, :L]
        pushes = R["push"][i, :L]
        probs = R["p"][i, :L]
        acts = R["act"][i, :L]
        confs = probs[np.arange(L), acts]
        vals = R["v"][i, :L]
        if won[i]:
            p_idx = np.flatnonzero(pushes)
            won_push_conf.extend(confs[p_idx].tolist())
            for k in p_idx:
                if k + 1 < L: dv_norm.append(vals[k+1] - vals[k])
            continue
        pnr, sf = find_pnr(boards, R["final"][i], cache)
        if pnr is None:
            if sf is None: unk += 1
            else:
                loops += 1
                seen = set(); rev = 0
                for b in boards:
                    kb = b.tobytes()
                    if kb in seen: rev += 1
                    seen.add(kb)
                revisit_loop.append(rev / max(L, 1))
        else:
            irrev += 1
            if dead[i]: dead_irrev += 1
            else: to_irrev += 1
            fstep = pnr - 1  # move that caused PNR
            fatal_step.append(fstep)
            fatal_push_idx.append(int(pushes[:fstep+1].sum()))
            if fstep < L:
                fatal_conf.append(float(confs[fstep]))
            if fstep + 1 < L:
                dv_fatal.append(float(vals[fstep+1] - vals[fstep]))
                post_len.append(L - pnr)
                seen = set(b.tobytes() for b in boards[:pnr])
                rev = 0
                for b in boards[pnr:]:
                    kb = b.tobytes()
                    if kb in seen: rev += 1
                    seen.add(kb)
                revisit_post.append(rev / max(L - pnr, 1))
                # Collect pre/post PNR for probe
                for t in range(L):
                    probe_X.append(R["feat"][i, t])
                    if "feat_sp" in R:
                        probe_Xsp.append(R["feat_sp"][i, t])
                        probe_Xrg.append(R["feat_reg"][i, t])
                    probe_y.append(1 if t >= pnr else 0)
                    probe_v.append(-vals[t])
                    probe_g.append(i)

    # Optimal length stratification
    print(f"\n================ {label} (n={n}) ================")
    print(f"  Won: {won.sum()} ({won.mean():.3f}) | Irrev: {irrev} ({irrev/n:.3f}; env_dead={dead_irrev}, postPNR_to={to_irrev}) | Solvable loops: {loops} ({loops/n:.3f}) | Unk: {unk}")
    # Win ratio vs optimal
    valid_w = [i for i in range(n) if won[i] and opt_moves[i] and opt_moves[i] > 0]
    ratios = [T[i] / opt_moves[i] for i in valid_w]
    exact = [T[i] == opt_moves[i] for i in valid_w]
    print(f"  Win efficiency (n={len(valid_w)}): mean_ratio={np.mean(ratios):.3f}x, exact_opt={np.mean(exact):.3f}, mean_excess={np.mean([T[i]-opt_moves[i] for i in valid_w]):.1f}")
    print(f"  Win rate by optimal solution length:")
    for lo, hi in [(0, 45), (46, 55), (56, 70), (71, 200)]:
        idxs = [i for i in range(n) if opt_moves[i] is not None and lo <= opt_moves[i] <= hi]
        if idxs:
            print(f"    opt {lo:2d}-{hi:3d} (n={len(idxs):3d}): win={won[idxs].mean():.3f}")
    print(f"  Fatal push: median_step={np.median(fatal_step):.1f} (p25={np.percentile(fatal_step,25):.0f}, p75={np.percentile(fatal_step,75):.0f}), median_push#={np.median(fatal_push_idx):.1f}, post_PNR_to_len_med={np.median(post_len) if post_len else 0:.1f}")
    print(f"  Confidence: fatal_push med={np.median(fatal_conf):.4f} (p10={np.percentile(fatal_conf,10):.3f}) | won_push med={np.median(won_push_conf):.5f} (p10={np.percentile(won_push_conf,10):.3f})")
    print(f"  Value drop across fatal push: {np.median(dv_fatal) if dv_fatal else 0:+.3f} (mean {np.mean(dv_fatal) if dv_fatal else 0:+.3f}) vs normal push {np.median(dv_norm):+.3f}")
    print(f"  Revisit rate: solvable_loops={np.mean(revisit_loop) if revisit_loop else 0:.3f}, post_PNR_timeouts={np.mean(revisit_post) if revisit_post else 0:.3f}")
    if probe_X:
        X = np.array(probe_X, dtype=np.float32)
        y = np.array(probe_y, dtype=np.int32)
        v = np.array(probe_v, dtype=np.float32)
        g = np.array(probe_g, dtype=np.int32)
        v_auc = auc_score(y, v)
        p_auc = linear_probe_auc(X, y, g)
        extra = ""
        if probe_Xsp:
            sp_auc = linear_probe_auc(np.array(probe_Xsp, dtype=np.float32), y, g)
            rg_auc = linear_probe_auc(np.array(probe_Xrg, dtype=np.float32), y, g)
            extra = f" | spatial_only={sp_auc:.3f}, reg_only={rg_auc:.3f}"
        print(f"  Post-PNR detection (within failed games): value_AUC={v_auc:.3f} | pooled_probe_AUC={p_auc:.3f}{extra}")
    # Also check t=0 value AUC for predicting win vs fail
    v0 = R["v"][:, 0]
    print(f"  t=0 value AUC (win vs fail): {auc_score(won.astype(int), v0):.3f} | t=0 conf won={R['p'][won,0].max(-1).mean():.4f} vs fail={R['p'][~won,0].max(-1).mean():.4f}")

if __name__ == "__main__":
    t0 = time.time()
    n = 256
    # Precompute optimal moves for the 256 boards
    env = SokobanEnv(n, max_steps=200)
    env.load_levels(HARD_FILE)
    ids = np.arange(n, dtype=np.int32)
    env.reset(ids, ids)
    cache = {}
    opt_moves = [solvable(env.obs[i].copy(), cache) for i in range(n)]
    print(f"Solved {sum(1 for m in opt_moves if m and m>0)}/{n} initial boards in {time.time()-t0:.1f}s", flush=True)

    drc, _, _ = load_drc("weights/drc/medium/model.pt", "cpu")
    m_m1, _, _ = load_loop("weights/loop/medium/model.pt", "cpu")
    m_t8, _, _ = load_loop("weights/loop/medium-8tick/model.pt", "cpu")

    R_drc = rollout_full(drc, False, n=n, init_ticks=8, ticks=4)
    analyze("drc-medium (353k, 8:4)", R_drc, opt_moves, cache)

    R_m1 = rollout_full(m_m1, True, n=n, init_ticks=8, ticks=4)
    analyze("loop-medium (77k, 8:4)", R_m1, opt_moves, cache)

    R_t8 = rollout_full(m_t8, True, n=n, init_ticks=16, ticks=8)
    analyze("loop-medium-8tick (77k, 16:8)", R_t8, opt_moves, cache)
    print(f"\nTotal elapsed: {time.time()-t0:.1f}s")
