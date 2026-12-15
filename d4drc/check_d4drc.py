"""Verification & benchmark suite for D4DRC.

Checks:
  1. Exact D4 group tables vs zero/drc.py (FORWARD / INVERSE / transform).
  2. Exact D4 equivariance of every layer (LiftConv, GroupConv, GroupLinear, LayerNorm).
  3. Exact D4 equivariance of full D4DRC across all 8 symmetries, multi-move recurrent
     rollouts with mid-batch resets, variable ticks, tied/untied, and 12x12/14x14 boards.
  4. Exact D4 invariance of gradients (grad(sym=k) == grad(sym=0)).
  5. Parameter & 5090 SMEM budget printout across candidate configs.
  6. Mini PPO training + save/resume smoke test + MPS speed benchmark vs standard DRC.

Run from sokoban/:
    python -m d4drc.check_d4drc
"""
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from d4drc.group import (
    D4_DIR_ORIS,
    D4_FORWARD_ACT,
    D4_INV,
    D4_MUL,
    D4GroupConv2d,
    D4GroupLinear,
    D4LayerNorm,
    D4LiftConv2d,
)
from d4drc.model import D4DRC
from soko.env import ROOT, SokobanEnv
from zero.drc import DRC, FORWARD, INVERSE, augment, transform


def rho_spatial(feat: torch.Tensor, sym: int) -> torch.Tensor:
    """Apply regular representation rho(sym) to spatial feature map [B, C*8, H, W]."""
    b, ch, h, w = feat.shape
    c = ch // 8
    x = feat.view(b, c, 8, h, w)
    # Fiber permutation: output ori ho reads from input ori sym^{-1} * ho.
    g_inv = int(D4_INV[sym])
    src_oris = torch.tensor([int(D4_MUL[g_inv, ho]) for ho in range(8)], device=feat.device)
    x = x.index_select(2, src_oris)
    # Spatial transform T_sym: rot90(k = sym % 4) CCW, then flip W if sym >= 4.
    k = sym % 4
    if k:
        x = torch.rot90(x, k=k, dims=(-2, -1))
    if sym >= 4:
        x = torch.flip(x, dims=(-1,))
    return x.reshape(b, ch, h, w)


def rho_vec(vec: torch.Tensor, sym: int) -> torch.Tensor:
    """Apply regular representation rho(sym) to non-spatial vector [B, C*8]."""
    b, ch = vec.shape
    c = ch // 8
    x = vec.view(b, c, 8)
    g_inv = int(D4_INV[sym])
    src_oris = torch.tensor([int(D4_MUL[g_inv, ho]) for ho in range(8)], device=vec.device)
    return x.index_select(2, src_oris).reshape(b, ch)


def check_tables():
    # Verify D4_FORWARD_ACT matches zero/drc.py FORWARD exactly.
    assert np.array_equal(D4_FORWARD_ACT, FORWARD), f"FORWARD mismatch:\n{D4_FORWARD_ACT}\nvs\n{FORWARD}"
    for a in range(8):
        assert D4_MUL[a, D4_INV[a]] == 0 and D4_MUL[D4_INV[a], a] == 0
        for b in range(8):
            for c in range(8):
                assert D4_MUL[D4_MUL[a, b], c] == D4_MUL[a, D4_MUL[b, c]]
    print("[OK] D4 group axioms & action tables match zero/drc.py")


def check_layers():
    torch.manual_seed(0)
    x_scalar = torch.randn(3, 4, 10, 10)
    lift = D4LiftConv2d(4, 5)
    gconv = D4GroupConv2d(5, 6)
    glin = D4GroupLinear(6, 4)
    gln = D4LayerNorm(4)

    y_lift = lift(x_scalar)
    y_conv = gconv(y_lift)
    y_pool = y_conv.mean(dim=(2, 3))
    y_lin = glin(y_pool)
    y_ln = gln(y_lin)

    max_err = {"lift": 0.0, "gconv": 0.0, "glin": 0.0, "gln": 0.0}
    for sym in range(8):
        xs = torch.from_numpy(transform(x_scalar.numpy(), sym).copy())
        yl = lift(xs)
        yc = gconv(yl)
        yp = yc.mean(dim=(2, 3))
        yn = glin(yp)
        ynorm = gln(yn)

        max_err["lift"] = max(max_err["lift"], (yl - rho_spatial(y_lift, sym)).abs().max().item())
        max_err["gconv"] = max(max_err["gconv"], (yc - rho_spatial(y_conv, sym)).abs().max().item())
        max_err["glin"] = max(max_err["glin"], (yn - rho_vec(y_lin, sym)).abs().max().item())
        max_err["gln"] = max(max_err["gln"], (ynorm - rho_vec(y_ln, sym)).abs().max().item())

    for name, err in max_err.items():
        assert err < 1e-5, f"{name} equivariance error too large: {err}"
    print(f"[OK] Layer equivariance max errors: { {k: f'{v:.2e}' for k, v in max_err.items()} }")


def check_model_equivariance():
    env = SokobanEnv(6, max_steps=120)
    lvls = env.load_levels(Path(ROOT) / "data/boxoban-levels/hard/000.txt")
    env.reset(np.arange(6), list(lvls[:6]))

    # Collect a 6-step trajectory with a mid-batch reset at step 3.
    obs_seq = []
    first_seq = []
    rng = np.random.default_rng(7)
    for t in range(6):
        if t == 3:
            env.reset(np.array([1, 4]), [lvls[10], lvls[11]])
        obs_seq.append(env.obs.copy())
        first_seq.append(env.steps == 0)
        env.step(rng.integers(4, size=6, dtype=np.uint8))

    for tied in (False, True):
        torch.manual_seed(123)
        model = D4DRC(groups=4, layers=3, ticks=3, init_ticks=6, tied=tied, head_groups=8).eval()

        # Run canonical rollout (sym=0) with both forward() and step_static().
        state_f = None
        state_s = None
        ref_logits, ref_vals = [], []
        with torch.no_grad():
            for t in range(6):
                ob = torch.from_numpy(obs_seq[t])
                ft = torch.from_numpy(first_seq[t])
                lf, vf, state_f = model(ob, state_f, first_seq[t])
                ls, vs, state_s = model.step_static(ob, state_s, ft)
                assert (lf - ls).abs().max().item() < 1e-5, "forward vs step_static mismatch"
                assert (vf - vs).abs().max().item() < 1e-5, "forward vs step_static value mismatch"
                ref_logits.append(lf)
                ref_vals.append(vf)

        max_l_err = max_v_err = max_h_err = 0.0
        for sym in range(8):
            syms = np.full(6, sym, dtype=np.uint8)
            st = None
            with torch.no_grad():
                for t in range(6):
                    ob_s = torch.from_numpy(augment(obs_seq[t], syms))
                    lg, vl, st = model(ob_s, st, first_seq[t])
                    # Expected: lg[:, FORWARD[sym, a]] == ref_logits[t][:, a]
                    # Equivalently: lg[:, FORWARD[sym]] == ref_logits[t]
                    aligned = lg[:, FORWARD[sym]]
                    max_l_err = max(max_l_err, (aligned - ref_logits[t]).abs().max().item())
                    max_v_err = max(max_v_err, (vl - ref_vals[t]).abs().max().item())
            for x_ref, x_sym in zip(state_f, st):
                max_h_err = max(max_h_err, (x_sym - rho_spatial(x_ref, sym)).abs().max().item())

        assert max_l_err < 1e-5 and max_v_err < 1e-5 and max_h_err < 1e-5, (max_l_err, max_v_err, max_h_err)
        print(
            f"[OK] Multi-move equivariance (tied={tied}): "
            f"logit={max_l_err:.2e}, val={max_v_err:.2e}, state={max_h_err:.2e}"
        )

    # Check non-10x10 boards (12x12 and 14x14).
    model = D4DRC(groups=4, layers=3, ticks=2, init_ticks=4, head_groups=8).eval()
    for sz in (12, 14):
        obs = torch.zeros(2, sz, sz, dtype=torch.uint8)
        obs[:, 0, :] = obs[:, -1, :] = obs[:, :, 0] = obs[:, :, -1] = 1
        obs[:, 2, 3] = 8  # player
        obs[:, 4, 5] = 4  # box
        obs[:, 7, 8] = 2  # goal
        with torch.no_grad():
            l0, v0, _ = model(obs)
            for sym in range(1, 8):
                obs_s = torch.from_numpy(transform(obs.numpy(), sym).copy())
                ls, vs, _ = model(obs_s)
                assert (ls[:, FORWARD[sym]] - l0).abs().max().item() < 1e-5
                assert (vs - v0).abs().max().item() < 1e-5
    print("[OK] Zero-shot 12x12 & 14x14 exact D4 equivariance")


def check_gradient_invariance():
    """Gradients on board transformed by any sym in D4 must match sym=0 identically."""
    env = SokobanEnv(4, max_steps=120)
    lvls = env.load_levels(Path(ROOT) / "data/boxoban-levels/hard/000.txt")
    env.reset(np.arange(4), list(lvls[:4]))
    obs0 = env.obs.copy()
    acts0 = np.array([0, 1, 2, 3], dtype=np.int64)
    tgts0 = torch.tensor([1.0, -0.5, 2.0, 0.25])

    torch.manual_seed(99)
    model = D4DRC(groups=4, layers=2, ticks=2, init_ticks=3, head_groups=8)

    def grads_for_sym(sym):
        model.zero_grad()
        syms = np.full(4, sym, dtype=np.uint8)
        ob = torch.from_numpy(augment(obs0, syms))
        ac = torch.from_numpy(FORWARD[sym, acts0].astype(np.int64))
        logits, val, _ = model(ob)
        loss = torch.nn.functional.cross_entropy(logits, ac) + 0.5 * torch.nn.functional.mse_loss(val, tgts0)
        loss.backward()
        return [p.grad.detach().clone() for p in model.parameters()]

    g0 = grads_for_sym(0)
    max_g_err = 0.0
    for sym in range(1, 8):
        gs = grads_for_sym(sym)
        for a, b in zip(g0, gs):
            max_g_err = max(max_g_err, (a - b).abs().max().item())
    assert max_g_err < 1e-5, f"Gradient invariance failed: {max_g_err}"
    print(f"[OK] Exact D4 gradient invariance across all 8 symmetries: max_err={max_g_err:.2e}")


def print_budgets():
    print("\n--- Parameter & 5090 SMEM Budgets (10x10 board, 99 KB CTA limit) ---")
    configs = [
        ("D4DRC-g4-3L (32ch)", dict(groups=4, layers=3, tied=False, head_groups=16)),
        ("D4DRC-g6-3L (48ch)", dict(groups=6, layers=3, tied=False, head_groups=16)),
        ("D4DRC-g8-3L (64ch)", dict(groups=8, layers=3, tied=False, head_groups=16)),
        ("D4DRC-g8-3L-tied (64ch)", dict(groups=8, layers=3, tied=True, head_groups=16)),
    ]
    for name, kw in configs:
        b = D4DRC(**kw).budget()
        print(
            f"  {name:24s} | params={b['params_total']:7,d} (cells={b['params_cells']:7,d}, head={b['params_head']:5,d}) "
            f"| bf16 SMEM={b['smem_total_bf16_kb']:5.1f} KB (mixed h16/c32={b['smem_mixed_h_bf16_c_fp32_kb']:5.1f} KB) "
            f"| FLOPs/tick={b['flops_per_tick_m']:5.1f}M"
        )


def benchmark_speed():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n--- Local Forward Speed Benchmark (device={device}, B=128, ticks=4) ---")
    obs = torch.zeros(128, 10, 10, dtype=torch.uint8, device=device)
    obs[:, 1, 1] = 8
    obs[:, 3, 4] = 4
    obs[:, 6, 7] = 2

    models = [
        ("DRC-32ch (353k)", DRC(width=32, layers=3, ticks=4, init_ticks=4).to(device).eval()),
        ("D4DRC-g6 48ch (98k)", D4DRC(groups=6, layers=3, ticks=4, init_ticks=4).to(device).eval()),
        ("D4DRC-g8 64ch (173k)", D4DRC(groups=8, layers=3, ticks=4, init_ticks=4).to(device).eval()),
    ]
    for name, m in models:
        with torch.no_grad():
            st = None
            for _ in range(3):
                _, _, st = m(obs, st)
            if device == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            steps = 20
            for _ in range(steps):
                _, _, st = m(obs, st)
            if device == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0
        print(f"  {name:24s} | {128 * steps / dt:8.0f} moves/s ({1000 * dt / steps:5.2f} ms / 128-board step)")


def check_train_smoke():
    """Run 2 PPO iterations + eval + checkpointing using a temporary run dir."""
    import subprocess, sys

    run_name = "_smoke_d4drc_test"
    run_dir = Path(ROOT) / "runs" / run_name
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    try:
        cmd = [
            sys.executable, "-m", "d4drc.train",
            "--run", run_name,
            "--device", "cpu",
            "--dataset", "boxoban",
            "--train-files", "1",
            "--groups", "4",
            "--layers", "2",
            "--head-groups", "8",
            "--ticks", "2",
            "--init-ticks", "4",
            "--tick-schedule", "2:1,4:2",
            "--envs", "8",
            "--minibatches", "2",
            "--unroll", "4",
            "--epochs", "1",
            "--iters", "2",
            "--eval-every", "2",
            "--eval-n", "8",
            "--hard-eval-n", "8",
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        assert (run_dir / "model.pt").exists()
        assert (run_dir / "metrics.jsonl").exists()
        # Test --resume for 1 more iter
        cmd_res = [sys.executable, "-m", "d4drc.train", "--run", run_name, "--device", "cpu", "--resume", "--iters", "3"]
        subprocess.run(cmd_res, cwd=ROOT, capture_output=True, text=True, check=True)
        # Test --eval-only
        cmd_ev = [sys.executable, "-m", "d4drc.train", "--run", run_name, "--device", "cpu", "--eval-only", "model", "--eval-ticks", "2"]
        ev = subprocess.run(cmd_ev, cwd=ROOT, capture_output=True, text=True, check=True)
        row = json.loads(ev.stdout.strip().splitlines()[-1])
        assert "eval" in row and "hard" in row["eval"]
        print("[OK] End-to-end PPO train + tick-schedule + checkpoint + resume + eval-only smoke test")
    finally:
        if run_dir.exists():
            import shutil
            shutil.rmtree(run_dir)


if __name__ == "__main__":
    check_tables()
    check_layers()
    check_model_equivariance()
    check_gradient_invariance()
    print_budgets()
    benchmark_speed()
    check_train_smoke()
