"""Phase 1: Head-to-head comparison, tick sweep, board overlap, memory reset, and stochastic pass@k
for d4drc-two-stage vs drc-medium vs loop-medium-8tick on MPS.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from d4drc.model import load_d4drc
from loop.model import load_loop
from soko.env import SokobanEnv
from drc.model import INVERSE, augment, load_drc

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
HARD_FILE = str(ROOT / "data/boxoban-levels/hard/002.txt")
MED_FILE = str(ROOT / "data/boxoban-levels/medium/valid/000.txt")
UNF_FILE = str(ROOT / "data/boxoban-levels/unfiltered/valid/000.txt")


@torch.inference_mode()
def eval_model(model, levels_file, n=256, max_steps=200, init_ticks=None, ticks=None,
               sym=0, reset_mem=False, temperature=0.0, init_noise=0.0, seed=0):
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
    seen = [set() for _ in range(n)]
    revisits = np.zeros(n, dtype=np.int32)
    sym_arr = np.full(n, sym, dtype=np.int64)
    first = np.ones(n, dtype=bool)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for step in range(max_steps):
        alive = np.flatnonzero(~done)
        if len(alive) == 0:
            break
        obs_alive = env.obs[alive].copy()
        for idx in alive:
            k = env.obs[idx].tobytes()
            if k in seen[idx]:
                revisits[idx] += 1
            seen[idx].add(k)
        o = augment(obs_alive, sym_arr[alive]) if sym != 0 else obs_alive
        o_t = torch.from_numpy(o).to(DEV)
        if reset_mem:
            st_in = None
            f_in = np.ones(len(alive), dtype=bool)
        else:
            if state is None:
                st_in = None
            elif isinstance(state, tuple):
                idx_t = torch.as_tensor(alive, device=DEV)
                st_in = tuple(x.index_select(0, idx_t) for x in state)
            else:
                idx_t = torch.as_tensor(alive, device=DEV)
                st_in = state.index_select(0, idx_t)
            f_in = first[alive]

        if init_noise > 0.0 and step == 0:
            # Run with tiny Gaussian noise injected into initial state before thinking
            planes, board = model._encode(o_t)
            noise_state = tuple(
                torch.randn(board.shape, generator=gen).to(DEV) * init_noise
                for _ in range(2 * model.layers)
            )
            itk = model.init_ticks if init_ticks is None else init_ticks
            st_out = model.think(board, noise_state, itk)
            logits, val = model._readout(st_out[-2], planes)
        else:
            logits, val, st_out = model(o_t, st_in, f_in, ticks=ticks, init_ticks=init_ticks)

        if temperature > 0.0:
            probs = (logits.float() / temperature).softmax(-1).cpu()
            act_aug = torch.multinomial(probs, 1, generator=gen).squeeze(1).numpy().astype(np.uint8)
        else:
            act_aug = logits.argmax(-1).cpu().numpy().astype(np.uint8)

        act = INVERSE[sym, act_aug] if sym != 0 else act_aug
        full_act = np.zeros(n, dtype=np.uint8)
        full_act[alive] = act

        if not reset_mem:
            if state is None:
                state = st_out
            elif isinstance(state, tuple):
                idx_t = torch.as_tensor(alive, device=DEV)
                for s_all, s_sub in zip(state, st_out):
                    s_all.index_copy_(0, idx_t, s_sub)
            else:
                idx_t = torch.as_tensor(alive, device=DEV)
                state.index_copy_(0, idx_t, st_out)

        first[alive] = False
        env.step(full_act)
        steps_taken[alive] += 1
        newly_done = (~done) & env.done.astype(bool)
        if newly_done.any():
            won[newly_done] = env.solved[newly_done].astype(bool)
            dead[newly_done] = env.deadlocked[newly_done].astype(bool) & ~won[newly_done]
            done[newly_done] = True

    timeout = ~won & ~dead
    return dict(
        n=n,
        win_rate=float(won.mean()),
        dead_rate=float(dead.mean()),
        timeout_rate=float(timeout.mean()),
        win_moves=float(steps_taken[won].mean()) if won.any() else 0.0,
        revisit_frac=float(revisits.sum() / max(steps_taken.sum(), 1)),
        won_mask=won,
        dead_mask=dead,
    )


def strip_masks(d):
    return {k: v for k, v in d.items() if not k.endswith("_mask")}


def main():
    t0 = time.time()
    print(f"Device: {DEV}", flush=True)
    d4_best, d4_args, d4_it = load_d4drc(ROOT / "weights/d4drc/two-stage/model.pt", DEV)
    drc, _, drc_it = load_drc(ROOT / "weights/drc/medium/model.pt", DEV)
    loop_t8, _, loop_it = load_loop(ROOT / "weights/loop/medium-8tick/model.pt", DEV)
    print(f"Loaded d4drc two-stage (iter={d4_it}), drc-medium (iter={drc_it}), loop-medium-8tick (iter={loop_it})", flush=True)

    out = {"device": DEV, "iters": {"d4drc": d4_it, "drc": drc_it, "loop_t8": loop_it}}

    # 1. Ladder eval
    print("\n=== 1. Ladder Eval ===", flush=True)
    ladder = {}
    for name, path, n in [("unfiltered_valid_256", UNF_FILE, 256),
                          ("medium_valid_256", MED_FILE, 256),
                          ("medium_valid_1000", MED_FILE, 1000),
                          ("hard_002_256", HARD_FILE, 256),
                          ("hard_002_1000", HARD_FILE, 1000)]:
        r84 = eval_model(d4_best, path, n=n, init_ticks=8, ticks=4)
        r322 = eval_model(d4_best, path, n=n, init_ticks=32, ticks=2)
        ladder[name] = {"d4drc_8_4": strip_masks(r84), "d4drc_32_2": strip_masks(r322)}
        print(f"  {name:20s}  8:4={r84['win_rate']*100:5.1f}% (dead {r84['dead_rate']*100:4.1f}%)  "
              f"32:2={r322['win_rate']*100:5.1f}% (dead {r322['dead_rate']*100:4.1f}%)", flush=True)
    out["ladder"] = ladder

    # 2. Full tick sweep on hard/002 n=1000
    print("\n=== 2. Tick Sweep on hard/002 (n=1000) ===", flush=True)
    configs = [
        (1, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4),
        (16, 2), (16, 4), (16, 8), (32, 2), (32, 4), (64, 2), (64, 4), (128, 2),
    ]
    sweep = {}
    d4_masks = {}
    for itk, tk in configs:
        t1 = time.time()
        r = eval_model(d4_best, HARD_FILE, n=1000, init_ticks=itk, ticks=tk)
        key = f"{itk}:{tk}"
        sweep[key] = strip_masks(r)
        if key in ("8:4", "32:2", "64:2"):
            d4_masks[key] = r["won_mask"]
        print(f"  {key:6s}  win={r['win_rate']*100:5.1f}%  dead={r['dead_rate']*100:4.1f}%  "
              f"to={r['timeout_rate']*100:4.1f}%  moves={r['win_moves']:4.1f}  "
              f"rev={r['revisit_frac']*100:4.1f}%  ({time.time()-t1:.1f}s)", flush=True)
    out["tick_sweep_1000"] = sweep

    # 3. Memory reset ablation (n=256)
    print("\n=== 3. Cross-move Memory Reset (n=256, hard/002) ===", flush=True)
    mem_reset = {}
    for itk, tk in [(8, 4), (8, 8), (16, 16)]:
        r = eval_model(d4_best, HARD_FILE, n=256, init_ticks=itk, ticks=tk, reset_mem=True)
        mem_reset[f"{itk}:{tk}"] = strip_masks(r)
        print(f"  reset_mem {itk}:{tk} -> win={r['win_rate']*100:5.1f}% dead={r['dead_rate']*100:4.1f}%", flush=True)
    out["memory_reset_256"] = mem_reset

    # 4. Board overlap vs drc-medium (n=1000 & n=256 D4 union) and loop-medium-8tick (n=256)
    print("\n=== 4. Board-level Overlap on hard/002 ===", flush=True)
    drc_1000 = eval_model(drc, HARD_FILE, n=1000, init_ticks=8, ticks=4)
    drc_322_1000 = eval_model(drc, HARD_FILE, n=1000, init_ticks=32, ticks=2)
    loop_256 = eval_model(loop_t8, HARD_FILE, n=256, init_ticks=16, ticks=8)

    # D4-8x union for drc-medium on n=256
    drc_d4_union_256 = np.zeros(256, dtype=bool)
    for s in range(8):
        rs = eval_model(drc, HARD_FILE, n=256, init_ticks=8, ticks=4, sym=s)
        drc_d4_union_256 |= rs["won_mask"]

    def overlap_stats(a, b, na, nb):
        return {
            "a": na, "b": nb, "n": int(len(a)),
            "a_wins": int(a.sum()), "b_wins": int(b.sum()),
            "both": int((a & b).sum()),
            "a_only": int((a & ~b).sum()),
            "b_only": int((~a & b).sum()),
            "neither": int((~a & ~b).sum()),
            "union": int((a | b).sum()),
        }

    overlaps = [
        overlap_stats(d4_masks["8:4"], drc_1000["won_mask"], "d4drc_8:4", "drc_8:4"),
        overlap_stats(d4_masks["32:2"], drc_322_1000["won_mask"], "d4drc_32:2", "drc_32:2"),
        overlap_stats(d4_masks["8:4"], d4_masks["32:2"], "d4drc_8:4", "d4drc_32:2"),
        overlap_stats(d4_masks["32:2"], d4_masks["64:2"], "d4drc_32:2", "d4drc_64:2"),
        overlap_stats(d4_masks["8:4"][:256], drc_d4_union_256, "d4drc_8:4_256", "drc_d4_union_256"),
        overlap_stats(d4_masks["32:2"][:256], drc_d4_union_256, "d4drc_32:2_256", "drc_d4_union_256"),
        overlap_stats(d4_masks["8:4"][:256], loop_256["won_mask"], "d4drc_8:4_256", "loop_t8_256"),
    ]
    for ov in overlaps:
        print(f"  {ov['a']} ({ov['a_wins']}/{ov['n']}) vs {ov['b']} ({ov['b_wins']}/{ov['n']}): "
              f"both={ov['both']} a_only={ov['a_only']} b_only={ov['b_only']} neither={ov['neither']} union={ov['union']}", flush=True)
    out["overlaps"] = overlaps
    out["drc_1000_8_4"] = strip_masks(drc_1000)
    out["drc_1000_32_2"] = strip_masks(drc_322_1000)
    out["loop_256_16_8"] = strip_masks(loop_256)

    # 5. Stochastic sampling pass@k and initial-state noise pass@k (n=256, hard/002)
    print("\n=== 5. Stochastic pass@k & Init-Noise pass@k (n=256, hard/002) ===", flush=True)
    pass_k = {}
    for label, kwargs in [
        ("temp_0.3_8:4", dict(init_ticks=8, ticks=4, temperature=0.3)),
        ("temp_0.6_8:4", dict(init_ticks=8, ticks=4, temperature=0.6)),
        ("temp_1.0_8:4", dict(init_ticks=8, ticks=4, temperature=1.0)),
        ("temp_0.6_32:2", dict(init_ticks=32, ticks=2, temperature=0.6)),
        ("temp_1.0_32:2", dict(init_ticks=32, ticks=2, temperature=1.0)),
        ("noise_0.05_8:4", dict(init_ticks=8, ticks=4, init_noise=0.05)),
        ("noise_0.20_8:4", dict(init_ticks=8, ticks=4, init_noise=0.20)),
        ("noise_0.50_8:4", dict(init_ticks=8, ticks=4, init_noise=0.50)),
    ]:
        union = np.zeros(256, dtype=bool)
        single = []
        by_k = {}
        for k in range(1, 17):
            r = eval_model(d4_best, HARD_FILE, n=256, seed=k, **kwargs)
            single.append(r["win_rate"])
            union |= r["won_mask"]
            if k in (1, 4, 8, 16):
                by_k[f"pass@{k}"] = float(union.mean())
        by_k["mean_pass@1"] = float(np.mean(single))
        pass_k[label] = by_k
        print(f"  {label:16s}  mean@1={by_k['mean_pass@1']*100:5.1f}%  "
              f"pass@4={by_k['pass@4']*100:5.1f}%  pass@8={by_k['pass@8']*100:5.1f}%  "
              f"pass@16={by_k['pass@16']*100:5.1f}%", flush=True)
    out["pass_k_256"] = pass_k

    # Also check union across tick schedules [8:4, 16:4, 32:2, 64:2] on n=1000
    u_ticks = d4_masks["8:4"] | d4_masks["32:2"] | d4_masks["64:2"]
    out["tick_union_1000"] = float(u_ticks.mean())
    print(f"\n  Union of (8:4, 32:2, 64:2) on n=1000: {u_ticks.mean()*100:.1f}%", flush=True)

    out_path = ROOT / "results/interp/d4drc/phase1_compare.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
