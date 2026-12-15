import time, sys, json, torch
import numpy as np
sys.path.insert(0, "/Users/boop/code/ml/sokoban")
from loop.model import load_loop
from zero.drc import load_drc, augment, INVERSE
from soko.env import SokobanEnv

HARD_FILE = "data/boxoban-levels/hard/002.txt"
MED_FILE  = "data/boxoban-levels/medium/valid/000.txt"

def eval_model(model, levels_file, n=256, max_steps=200, init_ticks=None, ticks=None, sym=0, reset_mem=False, zero_registers=False):
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(levels_file)
    ids = np.arange(n, dtype=np.int32)
    env.reset(ids, ids)
    state = None
    done = np.zeros(n, dtype=bool)
    won = np.zeros(n, dtype=bool)
    dead = np.zeros(n, dtype=bool)
    steps_taken = np.zeros(n, dtype=np.int32)
    sym_arr = np.full(n, sym, dtype=np.int64)
    first = np.ones(n, dtype=bool)
    with torch.no_grad():
        for step in range(max_steps):
            alive = np.flatnonzero(~done)
            if len(alive) == 0:
                break
            obs_alive = env.obs[alive].copy()
            o = augment(obs_alive, sym_arr[alive]) if sym != 0 else obs_alive
            o_t = torch.from_numpy(o)
            if reset_mem:
                st_in = None
                f_in = np.ones(len(alive), dtype=bool)
            else:
                if state is None:
                    st_in = None
                elif isinstance(state, tuple):
                    st_in = tuple(x[alive] for x in state)
                else:
                    st_in = state[alive]
                f_in = first[alive]
            logits, val, st_out = model(o_t, st_in, f_in, ticks=ticks, init_ticks=init_ticks)
            if zero_registers and not isinstance(st_out, tuple):
                st_out[:, 100:] = 0.0
            act_aug = logits.argmax(-1).numpy().astype(np.uint8)
            act = INVERSE[sym, act_aug] if sym != 0 else act_aug
            full_act = np.zeros(n, dtype=np.uint8)
            full_act[alive] = act
            if not reset_mem:
                if state is None:
                    state = st_out
                elif isinstance(state, tuple):
                    for s_all, s_sub in zip(state, st_out):
                        s_all[alive] = s_sub
                else:
                    state[alive] = st_out
            env.step(full_act)
            first[:] = False
            newly = (~done) & env.done.astype(bool)
            if newly.any():
                won[newly] = env.solved[newly].astype(bool)
                dead[newly] = env.deadlocked[newly].astype(bool) & (~won[newly])
                steps_taken[newly] = step + 1
                done |= newly
    steps_taken[~done] = max_steps
    return won, dead, (~won) & (~dead), steps_taken

if __name__ == "__main__":
    t0 = time.time()
    m_t8, a_t8, _ = load_loop("weights/loop/medium-8tick/model.pt", "cpu")
    m_m1, a_m1, _ = load_loop("weights/loop/medium/model.pt", "cpu")
    drc, a_drc, _ = load_drc("weights/drc/medium/model.pt", "cpu")

    print("=== 1. Tick Sweep on hard/002 (n=256, max_steps=200) ===")
    for label, mod, pairs in [
        ("drc-medium (353k)", drc, [(4,2), (8,4), (16,8), (32,2), (32,8)]),
        ("loop-medium (77k, tr 8:4)", m_m1, [(4,2), (8,4), (16,4), (16,8), (32,4), (32,8)]),
        ("loop-medium-8tick (77k, tr 16:8)", m_t8, [(4,2), (8,4), (16,4), (16,8), (24,8), (32,4), (32,8), (32,16)]),
    ]:
        print(f"\n-- {label} --", flush=True)
        for itk, tk in pairs:
            ts = time.time()
            w, d, to, st = eval_model(mod, HARD_FILE, n=256, max_steps=200, init_ticks=itk, ticks=tk)
            print(f"  {itk:2d}:{tk:<2d} | win={w.mean():.3f} ({w.sum():3d}) | dead={d.mean():.3f} | to={to.mean():.3f} | win_len={st[w].mean() if w.any() else 0:.1f} | {time.time()-ts:.1f}s", flush=True)

    print("\n=== 2. Persistent Memory & Register Ablation on hard/002 (n=256) ===", flush=True)
    for label, mod, itk, tk in [
        ("drc-medium 8:4", drc, 8, 4),
        ("loop-medium 8:4", m_m1, 8, 4),
        ("loop-medium-8tick 16:8", m_t8, 16, 8),
        ("loop-medium-8tick 16:16", m_t8, 16, 16),
    ]:
        w_p, d_p, to_p, _ = eval_model(mod, HARD_FILE, n=256, max_steps=200, init_ticks=itk, ticks=tk, reset_mem=False)
        w_r, d_r, to_r, _ = eval_model(mod, HARD_FILE, n=256, max_steps=200, init_ticks=itk, ticks=tk, reset_mem=True)
        extra = ""
        if mod is not drc:
            w_z, d_z, to_z, _ = eval_model(mod, HARD_FILE, n=256, max_steps=200, init_ticks=itk, ticks=tk, zero_registers=True)
            extra = f" | zero_reg_carry={w_z.mean():.3f}"
        print(f"  {label:22s} | persist={w_p.mean():.3f} (d={d_p.mean():.2f},t={to_p.mean():.2f}) | reset_every_move={w_r.mean():.3f} (d={d_r.mean():.2f},t={to_r.mean():.2f}) | drop={w_p.mean()-w_r.mean():+.3f}{extra}", flush=True)

    print("\n=== 3. D4-8x Symmetry Diversity & Overlap on hard/002 (n=256) ===", flush=True)
    drc_d4 = np.stack([eval_model(drc, HARD_FILE, n=256, max_steps=200, init_ticks=8, ticks=4, sym=s)[0] for s in range(8)])
    t8_d4  = np.stack([eval_model(m_t8, HARD_FILE, n=256, max_steps=200, init_ticks=16, ticks=8, sym=s)[0] for s in range(8)])
    m1_d4  = np.stack([eval_model(m_m1, HARD_FILE, n=256, max_steps=200, init_ticks=8, ticks=4, sym=s)[0] for s in range(8)])

    for label, mat in [("drc-medium (8:4)", drc_d4), ("loop-medium-8tick (16:8)", t8_d4), ("loop-medium (8:4)", m1_d4)]:
        per_sym = mat.mean(axis=1)
        union = mat.any(axis=0).mean()
        all8 = mat.all(axis=0).mean()
        none8 = (~mat.any(axis=0)).mean()
        cnt_win = mat.sum(axis=0)
        print(f"  {label:22s}: sym0={per_sym[0]:.3f} mean_sym={per_sym.mean():.3f} (range {per_sym.min():.3f}-{per_sym.max():.3f}) | D4-union={union:.3f} | all8={all8:.3f} none={none8:.3f} | mean_syms_won_if_any={cnt_win[cnt_win>0].mean():.2f}/8", flush=True)

    w_drc, w_t8 = drc_d4[0], t8_d4[0]
    u_drc, u_t8 = drc_d4.any(0), t8_d4.any(0)
    print(f"\n  Single-pass Venn (n=256): both={int((w_drc & w_t8).sum())}, DRC-only={int((w_drc & ~w_t8).sum())}, loop-only={int((~w_drc & w_t8).sum())}, neither={int((~w_drc & ~w_t8).sum())}")
    print(f"  D4-union Venn    (n=256): both={int((u_drc & u_t8).sum())}, DRC-only={int((u_drc & ~u_t8).sum())}, loop-only={int((~u_drc & u_t8).sum())}, neither={int((~u_drc & ~u_t8).sum())}")
    print(f"  Total elapsed: {time.time()-t0:.1f}s")
