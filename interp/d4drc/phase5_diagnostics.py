"""Phase 5: Targeted bottleneck diagnostics on D4-DRC:
1. Loop-breaker diagnostics (zero-search state-revisit action-tabu + reset-on-revisit) on hard/002 n=1000.
2. Live forget-gate bias nudge (+df) at 8:4 and 16:8 to test the f=0.32 memory-decay hypothesis.
3. Exact D4 board symmetry & near-tie check on failed boards.
4. Per-move logit margin & 2-cycle state oscillation check on solvable loops vs won games.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from d4drc.group import _transform_np
from d4drc.model import load_d4drc
from soko.env import SokobanEnv

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
HARD_FILE = str(ROOT / "data/boxoban-levels/hard/002.txt")


def check_d4_board_symmetries(boards):
    """Count how many boards have at least one non-trivial exact D4 symmetry."""
    sym_counts = np.zeros(len(boards), dtype=np.int32)
    for g in range(1, 8):
        aug = _transform_np(boards, g)
        sym_counts += (aug == boards).all(axis=(1, 2))
    return sym_counts


@torch.inference_mode()
def eval_loop_breakers(model, n=1000, init_ticks=8, ticks=4, mode="none", rethink_ticks=16, max_steps=200):
    """Single-pass zero-search diagnostics:
      - none: standard greedy
      - tabu_next: if argmax action would land on a previously visited board (or reverse last non-push move),
                   pick next-highest-prob action that doesn't revisit (uses 1-step forward rule check via sim?
                   Actually simpler: track visited board hashes + if we ALREADY revisited current board, forbid
                   the action we took LAST time we were on this exact board!)
      - tabu_action_on_state: if current board state was seen before, mask out actions previously taken from
                   THIS EXACT board state (no lookahead needed at all — pure memory of own past actions!).
      - reset_on_revisit: if current board state was seen before, zero (h, c) and run `rethink_ticks` ticks.
    """
    env = SokobanEnv(n, max_steps=max_steps)
    env.end_on_deadlock(True)
    env.load_levels(HARD_FILE)
    env.reset(np.arange(n), np.arange(n))
    state = None
    done = np.zeros(n, dtype=bool)
    won = np.zeros(n, dtype=bool)
    dead = np.zeros(n, dtype=bool)
    first = np.ones(n, dtype=bool)
    # Per-env dict: board_bytes -> bitmask of actions already tried from this exact board
    tried = [dict() for _ in range(n)]
    steps = np.zeros(n, dtype=np.int32)
    revisits = np.zeros(n, dtype=np.int32)
    tabu_triggers = 0

    for _ in range(max_steps):
        alive = np.flatnonzero(~done)
        if len(alive) == 0:
            break
        o = env.obs[alive].copy()
        reset_mask = np.zeros(len(alive), dtype=bool)
        for j, idx in enumerate(alive):
            k = o[j].tobytes()
            if k in tried[idx]:
                revisits[idx] += 1
                if mode == "reset_on_revisit":
                    reset_mask[j] = True
        o_t = torch.from_numpy(o).to(DEV)
        if state is None:
            st_in = None
            f_in = first[alive]
            itk = init_ticks
        else:
            idx_t = torch.as_tensor(alive, device=DEV)
            st_in = tuple(x.index_select(0, idx_t) for x in state)
            f_in = first[alive] | reset_mask
            itk = rethink_ticks if reset_mask.any() else init_ticks

        logits, val, st_out = model(o_t, st_in, f_in, ticks=ticks, init_ticks=itk)
        logits_np = logits.float().cpu().numpy()
        act = np.empty(len(alive), dtype=np.uint8)
        for j, idx in enumerate(alive):
            k = o[j].tobytes()
            prev_mask = tried[idx].get(k, 0)
            if mode == "tabu_action_on_state" and prev_mask != 0 and prev_mask != 15:
                lg = logits_np[j].copy()
                for a in range(4):
                    if prev_mask & (1 << a):
                        lg[a] = -1e9
                chosen = int(np.argmax(lg))
                if chosen != int(np.argmax(logits_np[j])):
                    tabu_triggers += 1
            else:
                chosen = int(np.argmax(logits_np[j]))
            act[j] = chosen
            tried[idx][k] = prev_mask | (1 << chosen)

        if state is None:
            state = st_out
        else:
            idx_t = torch.as_tensor(alive, device=DEV)
            for sa, ss in zip(state, st_out):
                sa.index_copy_(0, idx_t, ss)

        first[alive] = False
        full_act = np.zeros(n, dtype=np.uint8)
        full_act[alive] = act
        env.step(full_act)
        steps[alive] += 1
        nd = (~done) & env.done.astype(bool)
        if nd.any():
            won[nd] = env.solved[nd].astype(bool)
            dead[nd] = env.deadlocked[nd].astype(bool) & ~won[nd]
            done[nd] = True

    return dict(
        mode=mode, ticks=f"{init_ticks}:{ticks}", n=n,
        win=float(won.mean()), dead=float(dead.mean()), to=float((~won & ~dead).mean()),
        win_moves=float(steps[won].mean()) if won.any() else 0.0,
        revisit_frac=float(revisits.sum() / max(steps.sum(), 1)),
        tabu_triggers=int(tabu_triggers),
    )


@torch.inference_mode()
def test_forget_bias_nudge(model, n=500):
    """Test-time nudge to forget gate bias (+df) across all layers at 8:4 and 16:8."""
    G = model.groups
    orig_biases = [c.gates.bias.data.clone() for c in model.cells]
    results = {}
    for (itk, tk) in [(8, 4), (16, 8), (32, 2)]:
        results[f"{itk}:{tk}"] = {}
        for df in [-0.5, 0.0, 0.25, 0.5, 1.0]:
            for c, ob in zip(model.cells, orig_biases):
                c.gates.bias.data.copy_(ob)
                c.gates.bias.data[G:2 * G] += df
            r = eval_loop_breakers(model, n=n, init_ticks=itk, ticks=tk, mode="none")
            results[f"{itk}:{tk}"][f"{df:+.2f}"] = dict(win=r["win"], dead=r["dead"], to=r["to"])
            print(f"  f_bias {df:+.2f} @ {itk}:{tk} -> win={r['win']*100:5.1f}% dead={r['dead']*100:4.1f}% to={r['to']*100:4.1f}%", flush=True)
    for c, ob in zip(model.cells, orig_biases):
        c.gates.bias.data.copy_(ob)
    return results


def main():
    t0 = time.time()
    model, _, it = load_d4drc(ROOT / "weights/d4drc/two-stage/model.pt", DEV)
    out = {"iter": it}

    # 1. Exact board D4 symmetry check on hard/002 n=1000
    env = SokobanEnv(1000, max_steps=1)
    env.load_levels(HARD_FILE)
    env.reset(np.arange(1000), np.arange(1000))
    sym_cnt = check_d4_board_symmetries(env.obs.copy())
    out["exact_d4_symmetric_boards_in_hard002"] = int((sym_cnt > 0).sum())
    print(f"Exact D4-symmetric boards in hard/002 (n=1000): {(sym_cnt > 0).sum()}", flush=True)

    # 2. Zero-search loop breakers on hard/002 n=1000
    print("\n=== Zero-search Loop-Breaker Diagnostics (hard/002, n=1000) ===", flush=True)
    lb = {}
    for itk, tk in [(8, 4), (32, 2), (64, 2), (16, 8)]:
        for mode in ["none", "tabu_action_on_state", "reset_on_revisit"]:
            r = eval_loop_breakers(model, n=1000, init_ticks=itk, ticks=tk, mode=mode)
            key = f"{itk}:{tk}_{mode}"
            lb[key] = r
            print(f"  {key:28s}: win={r['win']*100:5.1f}% dead={r['dead']*100:4.1f}% "
                  f"to={r['to']*100:4.1f}% rev={r['revisit_frac']*100:4.1f}%", flush=True)
    out["loop_breakers"] = lb

    # 3. Forget-gate bias nudge
    print("\n=== Forget-Gate Bias Nudge (hard/002, n=500) ===", flush=True)
    out["forget_bias_nudge"] = test_forget_bias_nudge(model, n=500)

    p = ROOT / "results/interp/d4drc/phase5_diagnostics.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f"\nSaved {p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
