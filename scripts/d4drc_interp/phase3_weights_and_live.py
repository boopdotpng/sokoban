"""Phase 3: Static weight anatomy, D4-irrep fiber decomposition, live gate/state dynamics,
per-group & subcomponent ablations, effective rank, and tick-by-tick plan probes for D4-DRC.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from d4drc.group import D4_DIR_ORIS, D4_FORWARD_ACT, D4_INV, D4_MUL
from d4drc.model import load_d4drc, pool
from soko.env import SokobanEnv

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
HARD_FILE = str(ROOT / "data/boxoban-levels/hard/002.txt")


def build_d4_irrep_basis():
    """Orthonormal 8x8 change-of-basis matrix on the D4 regular representation:
      0: A1 (fully D4-invariant scalar)
      1: A2 (pseudoscalar / chirality: +1 rotations, -1 reflections)
      2: B1 (axis parity: +1 on {0,2,4,6}, -1 on {1,3,5,7} -> horiz vs vert)
      3: B2 (diag parity: +1 on {0,2,5,7}, -1 on {1,3,4,6})
      4,5: E_x, E_y (2D directional vector irrep — encodes U/D/L/R!)
      6,7: E'_x, E'_y (second copy of 2D irrep in regular rep, reflection-odd directional)
    Verified orthonormal: Q @ Q.T = I.
    """
    # Recall sym = 0..3: rot90(k) CCW; sym = 4..7: rot90(k) then hflip.
    # D4_FORWARD_ACT[g, 0] tells which direction (0=U,1=D,2=L,3=R) "up" maps to under g.
    # Let's construct exact orthogonal subspaces using unit vectors of action directions!
    # Action unit vectors: U=(0,1), D=(0,-1), L=(-1,0), R=(1,0)
    act_xy = np.array([[0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]])
    # Orientation g maps "up" to act_xy[forward_act[g, 0]] and "right" to act_xy[forward_act[g, 3]]
    u_vec = act_xy[D4_FORWARD_ACT[:, 0]]  # [8, 2]
    r_vec = act_xy[D4_FORWARD_ACT[:, 3]]  # [8, 2]
    det = np.array([1.0 if g < 4 else -1.0 for g in range(8)])
    # A1: constant
    a1 = np.ones(8)
    # A2: chirality (det)
    a2 = det.copy()
    # B1: u_y^2 - u_x^2 (+1 if up maps to vertical, -1 if horizontal)
    b1 = u_vec[:, 1] ** 2 - u_vec[:, 0] ** 2
    # B2: b1 * det
    b2 = b1 * det
    # E (even under stabilizing reflection — matches policy dir_oris!): u_vec[:, 0], u_vec[:, 1]
    e1_x, e1_y = u_vec[:, 0], u_vec[:, 1]
    # E' (odd under stabilizing reflection — orthogonal to E, spans remaining 2D): r_vec[:, 0], r_vec[:, 1]
    # Wait: check orthogonality of u_vec and r_vec!
    # For rotation g: r is 90deg CW from u, so (r_x, r_y) = (u_y, -u_x). For reflection: (-u_y, u_x).
    # So r_x = det * u_y and r_y = -det * u_x, which is orthogonal to u_x, u_y!
    e2_x = det * u_vec[:, 1]
    e2_y = -det * u_vec[:, 0]

    B = np.stack([a1, a2, b1, b2, e1_x, e1_y, e2_x, e2_y], axis=0)  # [8, 8]
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    err = np.abs(B @ B.T - np.eye(8)).max()
    assert err < 1e-6, f"Basis not orthonormal: err={err}"
    return B


def effective_rank(X):
    """Roy-Vetterli effective rank exp(H(s_i^2 / sum s_j^2)) and dims for 95%/99% var."""
    Xc = X - X.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = s ** 2
    p = ev / np.maximum(ev.sum(), 1e-12)
    p_nz = p[p > 1e-12]
    erank = float(np.exp(-(p_nz * np.log(p_nz)).sum()))
    cum = np.cumsum(p)
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    d99 = int(np.searchsorted(cum, 0.99) + 1)
    return dict(dim=int(X.shape[1]), erank=erank, d90=d90, d95=d95, d99=d99,
                top5_var=[float(x) for x in p[:5]])


def rank_auc(score, y):
    y = y.astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return None
    r = torch.as_tensor(score, dtype=torch.float64).argsort().argsort().numpy() + 1
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def fit_logreg_auc(X, y, groups, seed=0, epochs=250):
    with torch.inference_mode(False), torch.enable_grad():
        rng = np.random.default_rng(seed)
        ug = np.unique(groups)
        te_g = set(rng.choice(ug, max(1, len(ug) // 4), replace=False).tolist())
        te = np.array([g in te_g for g in groups])
        x = torch.tensor(X, dtype=torch.float32, device=DEV)
        mu, sd = x[~te].mean(0), x[~te].std(0) + 1e-4
        x = (x - mu) / sd
        yt = torch.tensor(y, dtype=torch.float32, device=DEV)
        w = torch.zeros(x.shape[1], device=DEV, requires_grad=True)
        b = torch.zeros(1, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.05)
        pos = yt[~te].mean().clamp(1e-3, 1 - 1e-3)
        wt = torch.where(yt[~te] > 0, 0.5 / pos, 0.5 / (1 - pos))
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(x[~te] @ w + b, yt[~te], weight=wt) + 1e-3 * w.square().sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            s = (x[te] @ w + b).cpu().numpy()
        return rank_auc(s, y[te])


def static_weight_anatomy(model):
    """Inspect all static D4-DRC parameters: encoder, inject, gates, readout."""
    G = model.groups
    out = {}

    # 1. Encoder: weight [G, 4, 9] -> norms per (group, plane)
    ew = model.enc_conv.weight.detach().cpu().numpy()  # [6, 4, 9]
    eb = model.enc_conv.bias.detach().cpu().numpy()
    plane_names = ["wall", "goal", "box", "player"]
    out["encoder"] = [
        dict(
            group=g, bias=float(eb[g]),
            plane_norms={plane_names[p]: float(np.linalg.norm(ew[g, p])) for p in range(4)},
            center_vs_nbr=float(np.linalg.norm(ew[g, :, 4]) / (np.linalg.norm(ew[g]) + 1e-8)),
        )
        for g in range(G)
    ]

    # 2. Cells: inject + gates
    B_d4 = build_d4_irrep_basis()
    layers_info = []
    for li, cell in enumerate(model.cells):
        iw = cell.inject.weight.detach().cpu().numpy()  # [G, 2*G, 8]
        ib = cell.inject.bias.detach().cpu().numpy()    # [G]
        # Split inject input into max_pool [:, :G, :] and mean_pool [:, G:, :]
        inj_max_norm = float(np.linalg.norm(iw[:, :G, :]))
        inj_mean_norm = float(np.linalg.norm(iw[:, G:, :]))
        # Spectral power of inject weights across D4 irreps (over the relative orientation dim 8)
        iw_spec = np.einsum("ij,abj->abi", B_d4, iw)
        inj_irrep_frac = {
            "A1_inv": float((iw_spec[:, :, 0] ** 2).sum() / (iw ** 2).sum()),
            "A2_chiral": float((iw_spec[:, :, 1] ** 2).sum() / (iw ** 2).sum()),
            "B1B2_axis": float((iw_spec[:, :, 2:4] ** 2).sum() / (iw ** 2).sum()),
            "E_dir": float((iw_spec[:, :, 4:6] ** 2).sum() / (iw ** 2).sum()),
            "E2_odddir": float((iw_spec[:, :, 6:8] ** 2).sum() / (iw ** 2).sum()),
        }

        gw = cell.gates.weight.detach().cpu().numpy().reshape(4, G, 3, G, 8, 9)  # [gate, g_out, src, g_in, rel_ori, sp]
        gb = cell.gates.bias.detach().cpu().numpy().reshape(4, G)
        gate_names = ["i", "f", "o", "g"]
        src_names = ["board", "lower", "h_ctx"]
        block_norms = {}
        for gi, gn in enumerate(gate_names):
            block_norms[gn] = {src_names[si]: float(np.linalg.norm(gw[gi, :, si])) for si in range(3)}
        # Spatial footprint: center=4, cardinal=[1,3,5,7], diag=[0,2,6,8]
        sp_tot = (gw ** 2).sum()
        spatial_frac = dict(
            center=float((gw[..., 4] ** 2).sum() / sp_tot),
            cardinal=float((gw[..., [1, 3, 5, 7]] ** 2).sum() / sp_tot),
            diagonal=float((gw[..., [0, 2, 6, 8]] ** 2).sum() / sp_tot),
        )
        # Per-group forget gate bias and per-group total outgoing/incoming weight norms
        per_group = []
        for g in range(G):
            # Outgoing from h_ctx group g to all gates in this layer
            out_h_norm = float(np.linalg.norm(gw[:, :, 2, g]))
            in_board = float(np.linalg.norm(gw[:, g, 0]))
            in_lower = float(np.linalg.norm(gw[:, g, 1]))
            in_h = float(np.linalg.norm(gw[:, g, 2]))
            per_group.append(dict(
                group=g,
                biases={gn: float(gb[gi, g]) for gi, gn in enumerate(gate_names)},
                in_norms=dict(board=in_board, lower=in_lower, h_ctx=in_h),
                out_h_norm=out_h_norm,
                inj_in_norm=float(np.linalg.norm(iw[g])),
            ))
        layers_info.append(dict(
            layer=li,
            inject_max_norm=inj_max_norm,
            inject_mean_norm=inj_mean_norm,
            inject_irrep_frac=inj_irrep_frac,
            gate_block_norms=block_norms,
            gate_spatial_frac=spatial_frac,
            groups=per_group,
        ))
    out["layers"] = layers_info

    # 3. Readout head: head_fc [head_groups, 3*G, 8] -> split [player, max_pool, mean_pool]
    hw = model.head_fc.weight.detach().cpu().numpy()  # [16, 18, 8]
    pw = model.policy.weight.detach().cpu().numpy()[0]  # [16]
    vw = model.value.weight.detach().cpu().numpy()[0]   # [16]
    out["readout"] = dict(
        player_norm=float(np.linalg.norm(hw[:, :G])),
        max_pool_norm=float(np.linalg.norm(hw[:, G:2 * G])),
        mean_pool_norm=float(np.linalg.norm(hw[:, 2 * G:])),
        per_L2_group_readout_norm=[
            dict(
                group=g,
                player=float(np.linalg.norm(hw[:, g])),
                max_pool=float(np.linalg.norm(hw[:, G + g])),
                mean_pool=float(np.linalg.norm(hw[:, 2 * G + g])),
            )
            for g in range(G)
        ],
        policy_vs_value_head_cosine=float(np.dot(pw, vw) / (np.linalg.norm(pw) * np.linalg.norm(vw) + 1e-8)),
    )
    return out


@torch.inference_mode()
def run_ablations(model, n=256, init_ticks=8, ticks=4):
    """Comprehensive causal ablations on hard/002 (n=256):
      - baseline
      - zero each individual (layer, group) in (h, c)
      - zero global inject per layer & all layers
      - zero top-down L2->L0 feedback between ticks
      - zero readout inputs (player, max_pool, mean_pool)
    """
    env_levels = SokobanEnv(n, max_steps=200)
    env_levels.load_levels(HARD_FILE)
    expanded = model.expand_cells()
    G, L = model.groups, model.layers

    def play_with_hook(zero_group=None, zero_inject_layers=(), zero_feedback=False, zero_readout=None):
        env = SokobanEnv(n, max_steps=200)
        env.end_on_deadlock(True)
        env.load_levels(HARD_FILE)
        env.reset(np.arange(n), np.arange(n))
        state = None
        done = np.zeros(n, dtype=bool)
        won = np.zeros(n, dtype=bool)
        dead = np.zeros(n, dtype=bool)
        first = np.ones(n, dtype=bool)

        for _ in range(200):
            alive = np.flatnonzero(~done)
            if len(alive) == 0:
                break
            o_t = torch.from_numpy(env.obs[alive].copy()).to(DEV)
            planes, board = model._encode(o_t)
            if state is None:
                st = (torch.zeros_like(board),) * (2 * L)
            else:
                idx_t = torch.as_tensor(alive, device=DEV)
                st = tuple(x.index_select(0, idx_t) for x in state)
            nticks = init_ticks if first[alive].all() else ticks
            for _tk in range(nticks):
                lower = torch.zeros_like(st[-2]) if zero_feedback else st[-2]
                out_st = []
                for j in range(L):
                    iw, ib, gw, gb = expanded[j]
                    hj, cj = st[2 * j], st[2 * j + 1]
                    if j in zero_inject_layers:
                        ctx = torch.zeros(hj.shape[0], hj.shape[1], 1, 1, device=DEV, dtype=hj.dtype)
                    else:
                        ctx = F.linear(pool(hj), iw, ib)[:, :, None, None]
                    x = torch.cat((board, lower, hj + ctx), dim=1)
                    i_g, f_g, o_g, g_g = F.conv2d(x, gw, gb, padding=1).chunk(4, dim=1)
                    c_new = f_g.sigmoid() * cj + i_g.sigmoid() * g_g.tanh()
                    h_new = o_g.sigmoid() * c_new.tanh()
                    if zero_group is not None and zero_group[0] == j:
                        g0 = zero_group[1]
                        h_new[:, g0 * 8:(g0 + 1) * 8] = 0
                        c_new[:, g0 * 8:(g0 + 1) * 8] = 0
                    lower = h_new
                    out_st.extend((h_new, c_new))
                st = tuple(out_st)

            # Readout
            h_top = st[-2]
            player = (h_top * planes[:, 3:4]).sum((2, 3))
            mp = h_top.amax((2, 3))
            ap = h_top.mean((2, 3))
            if zero_readout == "player":
                player = torch.zeros_like(player)
            elif zero_readout == "max_pool":
                mp = torch.zeros_like(mp)
            elif zero_readout == "mean_pool":
                ap = torch.zeros_like(ap)
            feat = torch.cat((player, mp, ap), dim=1)
            z = F.silu(model.head_fc(model.head_norm(feat))).view(len(alive), model.head_groups, 8)
            ori_scores = model.policy(z.transpose(1, 2)).squeeze(-1)
            logits = ori_scores[:, model.dir_oris].mean(dim=-1).float()
            act = logits.argmax(-1).cpu().numpy().astype(np.uint8)

            if state is None:
                state = st
            else:
                idx_t = torch.as_tensor(alive, device=DEV)
                for sa, ss in zip(state, st):
                    sa.index_copy_(0, idx_t, ss)
            first[alive] = False
            full_act = np.zeros(n, dtype=np.uint8)
            full_act[alive] = act
            env.step(full_act)
            nd = (~done) & env.done.astype(bool)
            if nd.any():
                won[nd] = env.solved[nd].astype(bool)
                dead[nd] = env.deadlocked[nd].astype(bool) & ~won[nd]
                done[nd] = True

        return dict(win=float(won.mean()), dead=float(dead.mean()), to=float((~won & ~dead).mean()))

    res = {}
    res["baseline"] = play_with_hook()
    print(f"  baseline: win={res['baseline']['win']*100:.1f}% dead={res['baseline']['dead']*100:.1f}%", flush=True)

    # Structural ablations
    for name, kw in [
        ("zero_inject_L0", dict(zero_inject_layers=(0,))),
        ("zero_inject_L1", dict(zero_inject_layers=(1,))),
        ("zero_inject_L2", dict(zero_inject_layers=(2,))),
        ("zero_inject_ALL", dict(zero_inject_layers=(0, 1, 2))),
        ("zero_feedback_L2_to_L0", dict(zero_feedback=True)),
        ("zero_readout_player", dict(zero_readout="player")),
        ("zero_readout_max_pool", dict(zero_readout="max_pool")),
        ("zero_readout_mean_pool", dict(zero_readout="mean_pool")),
    ]:
        res[name] = play_with_hook(**kw)
        print(f"  {name:24s}: win={res[name]['win']*100:5.1f}% (d={((res[name]['win']-res['baseline']['win'])*100):+5.1f}pt) "
              f"dead={res[name]['dead']*100:4.1f}% to={res[name]['to']*100:4.1f}%", flush=True)

    # Per-group ablations (18 groups)
    res["per_group"] = {}
    for li in range(L):
        for g in range(G):
            k = f"L{li}_g{g}"
            r = play_with_hook(zero_group=(li, g))
            res["per_group"][k] = r
            print(f"  zero {k:6s}: win={r['win']*100:5.1f}% (d={((r['win']-res['baseline']['win'])*100):+5.1f}pt) "
                  f"dead={r['dead']*100:4.1f}% to={r['to']*100:4.1f}%", flush=True)
    return res


@torch.inference_mode()
def live_dynamics_and_probes(model, n=256):
    """Run live instrumentation on hard/002 (n=256):
      1. Move-0 ticks 1..32: policy convergence, entropy, ||dh||, ||dc||, live gate (i,f,o,g) stats,
         inject vs h norm ratio, c saturation, and tick-by-tick future-push plan probes!
      2. Full episode rollout (8:4): D4-irrep energy decomposition per (layer, group), effective rank
         of floor-cell activations, live gate stats comparing won vs failed/loop episodes,
         and per-layer & per-group plan probes (future visit, future push, future push dir).
    """
    G, L = model.groups, model.layers
    expanded = model.expand_cells()
    B_d4 = build_d4_irrep_basis()
    env = SokobanEnv(n, max_steps=200)
    env.end_on_deadlock(True)
    env.load_levels(HARD_FILE)
    env.reset(np.arange(n), np.arange(n))
    obs0 = env.obs.copy()
    o0_t = torch.from_numpy(obs0).to(DEV)
    planes0, board0 = model._encode(o0_t)

    # --- A. Move-0 tick-by-tick dynamics (ticks 1..32) ---
    st = (torch.zeros_like(board0),) * (2 * L)
    tick_actions = []
    tick_stats = []
    saved_tick_states = {}  # tick -> [n, 288, 100] float16 on CPU
    for tk in range(1, 33):
        prev_st = st
        lower = st[-2]
        out_st = []
        layer_gates = []
        for j in range(L):
            iw, ib, gw, gb = expanded[j]
            hj, cj = st[2 * j], st[2 * j + 1]
            ctx = F.linear(pool(hj), iw, ib)[:, :, None, None]
            x = torch.cat((board0, lower, hj + ctx), dim=1)
            i_g, f_g, o_g, g_g = F.conv2d(x, gw, gb, padding=1).chunk(4, dim=1)
            i_s, f_s, o_s, g_t = i_g.sigmoid(), f_g.sigmoid(), o_g.sigmoid(), g_g.tanh()
            c_new = f_s * cj + i_s * g_t
            h_new = o_s * c_new.tanh()
            lower = h_new
            out_st.extend((h_new, c_new))
            if tk in (1, 2, 4, 8, 16, 32):
                floor_m = ((o0_t & 1) == 0)[:, None, :, :].expand_as(h_new)
                layer_gates.append(dict(
                    i_mean=float(i_s[floor_m].mean()),
                    f_mean=float(f_s[floor_m].mean()),
                    o_mean=float(o_s[floor_m].mean()),
                    c_abs_mean=float(c_new[floor_m].abs().mean()),
                    c_sat_gt3=float((c_new[floor_m].abs() > 3.0).float().mean()),
                    ctx_to_h_ratio=float(ctx.norm() / (hj.norm() + 1e-6)),
                    dh_norm=float((h_new - hj).norm() / (n ** 0.5)),
                    dc_norm=float((c_new - cj).norm() / (n ** 0.5)),
                ))
        st = tuple(out_st)
        logits, val = model._readout(st[-2], planes0)
        probs = logits.softmax(-1)
        ent = float(-(probs * (probs + 1e-9).log()).sum(-1).mean())
        act = logits.argmax(-1).cpu().numpy()
        tick_actions.append(act)
        if tk in (1, 2, 4, 8, 16, 32):
            saved_tick_states[tk] = torch.cat([x.float().flatten(2) for x in st], 1).half().cpu().numpy()
            tick_stats.append(dict(tick=tk, entropy=ent, top_p=float(probs.amax(-1).mean()),
                                   v_mean=float(val.mean()), layers=layer_gates))

    # Action agreement with tick 32 and flip rate (will also split by won/timeout after rollout)
    tick_actions = np.stack(tick_actions, 0)  # [32, n]
    for ts in tick_stats:
        tk = ts["tick"]
        ts["agree_with_t32"] = float((tick_actions[tk - 1] == tick_actions[31]).mean())
        ts["flip_from_prev"] = float((tick_actions[tk - 1] != tick_actions[tk - 2]).mean()) if tk > 1 else 1.0

    # --- B. Full greedy 8:4 rollout on hard/002 n=256, recording gates, activations, trajectories ---
    env.reset(np.arange(n), np.arange(n))
    st = None
    alive = np.ones(n, dtype=bool)
    first = np.ones(n, dtype=bool)
    obs_list, act_list, alive_list = [], [], []
    # Collect floor-cell activations on a subset of steps for rank, irrep, and plan probes
    state_list = []
    # Live gate accumulators per (episode, layer, group)
    gate_acc = {k: np.zeros((n, L, G), dtype=np.float64) for k in ("i", "f", "o", "h_abs", "c_abs", "c_sat")}
    gate_cnt = np.zeros(n, dtype=np.float64)
    final = np.zeros((n, 10, 10), dtype=np.uint8)

    for step in range(200):
        if not alive.any():
            break
        o = env.obs.copy()
        idx_alive = np.flatnonzero(alive)
        o_t = torch.from_numpy(o[idx_alive]).to(DEV)
        planes, board = model._encode(o_t)
        if st is None:
            st_sub = (torch.zeros_like(board),) * (2 * L)
        else:
            idx_t = torch.as_tensor(idx_alive, device=DEV)
            st_sub = tuple(x.index_select(0, idx_t) for x in st)
        nticks = 8 if first[idx_alive].all() else 4
        floor_m = ((o_t & 1) == 0)  # [b, 10, 10]
        floor_cnt = floor_m.float().sum((1, 2)).clamp_min(1.0)  # [b]
        for tk in range(nticks):
            lower = st_sub[-2]
            out_st = []
            for j in range(L):
                iw, ib, gw, gb = expanded[j]
                hj, cj = st_sub[2 * j], st_sub[2 * j + 1]
                ctx = F.linear(pool(hj), iw, ib)[:, :, None, None]
                x = torch.cat((board, lower, hj + ctx), dim=1)
                i_g, f_g, o_g, g_g = F.conv2d(x, gw, gb, padding=1).chunk(4, dim=1)
                i_s, f_s, o_s, g_t = i_g.sigmoid(), f_g.sigmoid(), o_g.sigmoid(), g_g.tanh()
                c_new = f_s * cj + i_s * g_t
                h_new = o_s * c_new.tanh()
                lower = h_new
                out_st.extend((h_new, c_new))
                if tk == nticks - 1:
                    # Aggregate per (b, G) on floor cells
                    b = len(idx_alive)
                    fm = floor_m[:, None, None, :, :].float()
                    fc = floor_cnt[:, None]
                    for nm, ten in [("i", i_s), ("f", f_s), ("o", o_s),
                                    ("h_abs", h_new.abs()), ("c_abs", c_new.abs()),
                                    ("c_sat", (c_new.abs() > 3.0).float())]:
                        val_g = (ten.reshape(b, G, 8, 10, 10) * fm).sum((2, 3, 4)) / (8.0 * fc)
                        gate_acc[nm][idx_alive, j] += val_g.cpu().numpy()
            st_sub = tuple(out_st)
        gate_cnt[idx_alive] += 1

        logits, val = model._readout(st_sub[-2], planes)
        act_sub = logits.argmax(-1).cpu().numpy().astype(np.uint8)
        if st is None:
            st = st_sub
        else:
            idx_t = torch.as_tensor(idx_alive, device=DEV)
            for sa, ss in zip(st, st_sub):
                sa.index_copy_(0, idx_t, ss)

        # Save states for full rollout (float16)
        full_act = np.zeros(n, dtype=np.uint8)
        full_act[idx_alive] = act_sub
        obs_list.append(o)
        act_list.append(full_act)
        alive_list.append(alive.copy())
        # Save every step's state for won/probe analysis (keep memory small: [n, 288, 100] fp16 only every 2 steps or all)
        s_step = torch.cat([x.float().flatten(2) for x in st], 1).half().cpu().numpy()
        state_list.append(s_step)

        first[idx_alive] = False
        env.step(full_act)
        ended = alive & env.done.astype(bool)
        final[ended] = env.obs[ended]
        alive &= ~ended

    won = env.solved.astype(bool).copy()
    dead = env.deadlocked.astype(bool).copy() & ~won
    to = ~won & ~dead
    # Split move-0 convergence by episode outcome!
    for ts in tick_stats:
        tk = ts["tick"]
        ts["agree_t32_won"] = float((tick_actions[tk - 1, won] == tick_actions[31, won]).mean()) if won.any() else None
        ts["agree_t32_to"] = float((tick_actions[tk - 1, to] == tick_actions[31, to]).mean()) if to.any() else None
        ts["agree_t32_dead"] = float((tick_actions[tk - 1, dead] == tick_actions[31, dead]).mean()) if dead.any() else None
        if tk > 1:
            ts["flip_won"] = float((tick_actions[tk - 1, won] != tick_actions[tk - 2, won]).mean()) if won.any() else None
            ts["flip_to"] = float((tick_actions[tk - 1, to] != tick_actions[tk - 2, to]).mean()) if to.any() else None
    obs_arr = np.stack(obs_list, 1)      # [n, T, 10, 10]
    act_arr = np.stack(act_list, 1)      # [n, T]
    alive_arr = np.stack(alive_list, 1)  # [n, T]
    T_ep = alive_arr.sum(1)

    # Gate stats: overall and won vs timeout vs deadlock
    for k in gate_acc:
        gate_acc[k] /= np.maximum(gate_cnt[:, None, None], 1.0)
    gate_summary = {}
    for cohort_name, mask in [("all", np.ones(n, bool)), ("won", won), ("timeout", to), ("deadlock", dead)]:
        if not mask.any():
            continue
        gate_summary[cohort_name] = {
            f"L{li}_g{g}": {k: float(gate_acc[k][mask, li, g].mean()) for k in gate_acc}
            for li in range(L) for g in range(G)
        }

    # --- C. Effective rank + D4-irrep energy decomposition across floor cells in won games ---
    floor_vecs = []
    for i in np.flatnonzero(won):
        t = int(T_ep[i])
        for k in range(0, t, 2):
            cells = np.flatnonzero((obs_arr[i, k].ravel() & 1) == 0)
            floor_vecs.append(state_list[k][i][:, cells].T)  # [m, 288]
    X_won = np.concatenate(floor_vecs, axis=0).astype(np.float32)
    rng = np.random.default_rng(0)
    sub_idx = rng.choice(len(X_won), min(60_000, len(X_won)), replace=False)
    Xs = X_won[sub_idx]

    ranks = {
        "all_hc_288": effective_rank(Xs),
        "all_h_144": effective_rank(np.concatenate([Xs[:, 0:48], Xs[:, 96:144], Xs[:, 192:240]], 1)),
        "all_c_144": effective_rank(np.concatenate([Xs[:, 48:96], Xs[:, 144:192], Xs[:, 240:288]], 1)),
    }
    for li in range(L):
        h_sl = slice(li * 96, li * 96 + 48)
        c_sl = slice(li * 96 + 48, li * 96 + 96)
        ranks[f"L{li}_h_48"] = effective_rank(Xs[:, h_sl])
        ranks[f"L{li}_c_48"] = effective_rank(Xs[:, c_sl])
        ranks[f"L{li}_hc_96"] = effective_rank(Xs[:, li * 96:(li + 1) * 96])

    # D4-irrep decomposition of each (layer, h/c, group)'s 8-dim fiber!
    irrep_decomp = {}
    for li in range(L):
        for pi, pname in enumerate(("h", "c")):
            off = li * 96 + pi * 48
            for g in range(G):
                fg = Xs[:, off + g * 8:off + (g + 1) * 8]  # [N, 8]
                # Center across samples? No, also check both raw energy and centered variance!
                fg_c = fg - fg.mean(0, keepdims=True)
                proj = fg_c @ B_d4.T  # [N, 8]
                var = (proj ** 2).mean(0)
                tot = float(var.sum()) + 1e-12
                irrep_decomp[f"L{li}{pname}_g{g}"] = dict(
                    total_var=tot,
                    mean_abs=float(np.abs(fg).mean()),
                    A1_inv=float(var[0] / tot),
                    A2_chiral=float(var[1] / tot),
                    B1_axis=float(var[2] / tot),
                    B2_diag=float(var[3] / tot),
                    E_dir=float((var[4] + var[5]) / tot),
                    E2_odddir=float((var[6] + var[7]) / tot),
                )

    # --- D. Plan probes on won games (floor cells with no box), matching INTERP_LOOP.md Section 6 ---
    def compute_future_labels(boards, fin, actions):
        t_len = len(actions)
        seq = list(boards) + [fin]
        player = [int(np.flatnonzero(b.ravel() & 8)[0]) for b in seq]
        visit10 = np.zeros((t_len, 100), dtype=np.int8)
        push_dir = np.full((t_len, 100), -1, dtype=np.int8)
        nxt_p = np.full(100, -1, dtype=np.int8)
        for t in range(t_len - 1, -1, -1):
            p0, p1 = player[t], player[t + 1]
            if p1 != p0 and ((seq[t + 1] & 4) != (seq[t] & 4)).any():
                nxt_p[p1] = actions[t]
            push_dir[t] = nxt_p
            # Visit within next 10 moves
            for dt in range(1, min(11, t_len - t + 1)):
                visit10[t, player[t + dt]] = 1
        return visit10, push_dir

    px_all, py_vis, py_push, py_dir, p_grp = [], [], [], [], []
    # Also move-0 labels for tick-by-tick probes
    m0_vis, m0_push, m0_dir, m0_grp, m0_cells_by_ep = [], [], [], [], {}
    for i in np.flatnonzero(won):
        t = int(T_ep[i])
        vis10, pdir = compute_future_labels(obs_arr[i, :t], final[i], act_arr[i, :t])
        # Move 0 no-box floor cells
        c0 = np.flatnonzero(((obs_arr[i, 0].ravel() & 1) == 0) & ((obs_arr[i, 0].ravel() & 4) == 0))
        m0_cells_by_ep[i] = c0
        m0_vis.append(vis10[0, c0]); m0_push.append((pdir[0, c0] >= 0).astype(np.int8))
        m0_dir.append(pdir[0, c0]); m0_grp.append(np.full(len(c0), i))
        # Across episode (stride 3 to keep ~40k samples fast)
        for k in range(0, t, 3):
            fl = obs_arr[i, k].ravel()
            cells = np.flatnonzero(((fl & 1) == 0) & ((fl & 4) == 0))
            px_all.append(state_list[k][i][:, cells].T)
            py_vis.append(vis10[k, cells])
            py_push.append((pdir[k, cells] >= 0).astype(np.int8))
            py_dir.append(pdir[k, cells])
            p_grp.append(np.full(len(cells), i))

    PX = np.concatenate(px_all).astype(np.float32)
    YV = np.concatenate(py_vis)
    YP = np.concatenate(py_push)
    YD = np.concatenate(py_dir)
    PG = np.concatenate(p_grp)

    def eval_dir_auc(Xmat, ydir, grp):
        aucs = []
        for d in range(4):
            a = fit_logreg_auc(Xmat, (ydir == d).astype(np.int8), grp)
            if a is not None:
                aucs.append(a)
        return float(np.mean(aucs))

    plan_probes = {}
    for name, sl in [
        ("all_hc_288", slice(0, 288)),
        ("L0_hc_96", slice(0, 96)),
        ("L1_hc_96", slice(96, 192)),
        ("L2_hc_96", slice(192, 288)),
        ("L0_h_48", slice(0, 48)),
        ("L1_h_48", slice(96, 144)),
        ("L2_h_48", slice(192, 240)),
        ("L0_c_48", slice(48, 96)),
        ("L1_c_48", slice(144, 192)),
        ("L2_c_48", slice(240, 288)),
    ]:
        plan_probes[name] = dict(
            future_visit_10=fit_logreg_auc(PX[:, sl], YV, PG),
            future_push_any=fit_logreg_auc(PX[:, sl], YP, PG),
            future_push_dir=eval_dir_auc(PX[:, sl], YD, PG),
        )
        print(f"  probe {name:12s}: visit={plan_probes[name]['future_visit_10']:.3f} "
              f"push={plan_probes[name]['future_push_any']:.3f} dir={plan_probes[name]['future_push_dir']:.3f}", flush=True)

    # Per-group plan probes (each group's h+c = 16 dims!)
    per_group_probes = {}
    for li in range(L):
        for g in range(G):
            cols = list(range(li * 96 + g * 8, li * 96 + (g + 1) * 8)) + \
                   list(range(li * 96 + 48 + g * 8, li * 96 + 48 + (g + 1) * 8))
            Xg = PX[:, cols]
            per_group_probes[f"L{li}_g{g}"] = dict(
                future_visit_10=fit_logreg_auc(Xg, YV, PG),
                future_push_any=fit_logreg_auc(Xg, YP, PG),
                future_push_dir=eval_dir_auc(Xg, YD, PG),
            )

    # Tick-by-tick plan probes on move 0 (ticks 1, 2, 4, 8, 16, 32)
    M0V = np.concatenate(m0_vis)
    M0P = np.concatenate(m0_push)
    M0D = np.concatenate(m0_dir)
    M0G = np.concatenate(m0_grp)
    tick_probes = {}
    for tk in (1, 2, 4, 8, 16, 32):
        st_tk = saved_tick_states[tk]
        Xtk = np.concatenate([st_tk[i][:, m0_cells_by_ep[i]].T for i in np.flatnonzero(won)], 0).astype(np.float32)
        tick_probes[str(tk)] = dict(
            future_visit_10=fit_logreg_auc(Xtk, M0V, M0G),
            future_push_any=fit_logreg_auc(Xtk, M0P, M0G),
            future_push_dir=eval_dir_auc(Xtk, M0D, M0G),
        )
        print(f"  move0 tick {tk:2d}: visit={tick_probes[str(tk)]['future_visit_10']:.3f} "
              f"push={tick_probes[str(tk)]['future_push_any']:.3f} dir={tick_probes[str(tk)]['future_push_dir']:.3f}", flush=True)

    return dict(
        move0_ticks=tick_stats,
        live_gates=gate_summary,
        effective_ranks=ranks,
        irrep_decomp=irrep_decomp,
        plan_probes=plan_probes,
        per_group_probes=per_group_probes,
        move0_tick_probes=tick_probes,
    )


def main():
    t0 = time.time()
    print(f"Device: {DEV}", flush=True)
    model, args_saved, it = load_d4drc(ROOT / "weights/d4drc/two-stage/model.pt", DEV)
    print(f"Loaded d4drc two-stage (iter={it}, groups={model.groups}, width={model.width})", flush=True)

    print("\n=== 1. Static Weight Anatomy ===", flush=True)
    weights = static_weight_anatomy(model)
    for li, info in enumerate(weights["layers"]):
        print(f"  L{li}: inject max={info['inject_max_norm']:.2f} mean={info['inject_mean_norm']:.2f} "
              f"A1={info['inject_irrep_frac']['A1_inv']*100:.1f}% E_dir={info['inject_irrep_frac']['E_dir']*100:.1f}% | "
              f"spatial center={info['gate_spatial_frac']['center']*100:.1f}% card={info['gate_spatial_frac']['cardinal']*100:.1f}% diag={info['gate_spatial_frac']['diagonal']*100:.1f}%", flush=True)

    print("\n=== 2. Live Dynamics, D4-Irreps, Ranks & Plan Probes ===", flush=True)
    live = live_dynamics_and_probes(model, n=256)

    print("\n=== 3. Causal Ablations (hard/002 n=256, 8:4) ===", flush=True)
    abl = run_ablations(model, n=256, init_ticks=8, ticks=4)

    out = dict(iter=it, weights=weights, live=live, ablations=abl)
    out_path = ROOT / "results/interp/d4drc/phase3_weights_and_live.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
