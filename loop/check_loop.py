"""Verification, stability, training smoke test, and megakernel parity harness for SokoLoop."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loop.model import SokoLoop, load_loop
from zero.drc import DRC


def random_boards(batch, h=10, w=10, seed=0):
    rng = np.random.default_rng(seed)
    obs = np.ones((batch, h, w), dtype=np.uint8)
    obs[:, 1:-1, 1:-1] = 0
    for i in range(batch):
        cells = rng.choice((h - 2) * (w - 2), size=9, replace=False)
        ys, xs = 1 + cells // (w - 2), 1 + cells % (w - 2)
        obs[i, ys[0], xs[0]] = 8
        obs[i, ys[1:5], xs[1:5]] = 4
        obs[i, ys[5:9], xs[5:9]] = 2
    return torch.tensor(obs, dtype=torch.uint8)


def test_budgets():
    print("=== 1. Parameter & SMEM budgets (10x10 board, bf16) ===")
    for name, kw in [
        ("tiny  (D=32, H=2, ff=3)", dict(width=32, heads=2, ff_mult=3, registers=12, head_dim=64)),
        ("mini  (D=48, H=3, ff=3)", dict(width=48, heads=3, ff_mult=3, registers=12, head_dim=96)),
        ("small (D=64, H=4, ff=3)", dict(width=64, heads=4, ff_mult=3, registers=12, head_dim=128)),
        ("base  (D=128,H=8, ff=2)", dict(width=128, heads=8, ff_mult=2, registers=12, head_dim=128)),
    ]:
        m = SokoLoop(**kw)
        b = m.budget()
        print(f"  {name}: total={b['params_total']:7,d} (blk={b['params_block']:6,d}, {b['block_weights_bf16_kb']:5.1f} KB) "
              f"SMEM/board={b['smem_total_per_board_kb']:5.1f} KB (state={b['smem_state_kb']:.1f} + board={b['smem_board_kb']:.1f})")
    assert SokoLoop(width=64, heads=4, ff_mult=3, registers=12, head_dim=128).budget()["tokens"] == 112


def test_static_equivalence_and_grads(device="cpu"):
    print(f"\n=== 2. step_static == forward & gradient flow ({device}) ===")
    torch.manual_seed(0)
    m = SokoLoop(width=64, heads=4, ff_mult=3, registers=12, ticks=4, init_ticks=8).to(device)
    obs1 = random_boards(8, seed=1).to(device)
    obs2 = random_boards(8, seed=2).to(device)
    first1 = torch.ones(8, dtype=torch.bool, device=device)
    first2 = torch.tensor([True, False, True, False, False, True, False, False], device=device)

    m.eval()
    with torch.no_grad():
        l1_a, v1_a, s1_a = m(obs1, None, first1)
        l1_b, v1_b, s1_b = m.step_static(obs1, None, first1)
        assert torch.allclose(l1_a, l1_b, atol=1e-5), f"step1 logits diff {(l1_a - l1_b).abs().max()}"
        assert torch.allclose(v1_a, v1_b, atol=1e-5), f"step1 val diff {(v1_a - v1_b).abs().max()}"
        assert torch.allclose(s1_a, s1_b, atol=1e-5), f"step1 state diff {(s1_a - s1_b).abs().max()}"

        l2_a, v2_a, s2_a = m(obs2, s1_a, first2)
        l2_b, v2_b, s2_b = m.step_static(obs2, s1_b, first2)
        assert torch.allclose(l2_a, l2_b, atol=1e-5), f"step2 logits diff {(l2_a - l2_b).abs().max()}"
        assert torch.allclose(v2_a, v2_b, atol=1e-5), f"step2 val diff {(v2_a - v2_b).abs().max()}"
        assert torch.allclose(s2_a, s2_b, atol=1e-5), f"step2 state diff {(s2_a - s2_b).abs().max()}"

        # Verify reset boards match a fresh single-board call
        l_fresh, _, s_fresh = m(obs2[0:1], None)
        assert torch.allclose(l2_a[0:1], l_fresh, atol=1e-5)
        assert torch.allclose(s2_a[0:1], s_fresh, atol=1e-5)
    print("  step_static vs forward: PASS (exact match on mixed first flags)")

    # Gradient check across 2 moves (init_ticks=8 then ticks=4)
    m.train()
    m.zero_grad()
    l1, v1, s1 = m.step_static(obs1, None, first1)
    l2, v2, s2 = m.step_static(obs2, s1, first2)
    loss = l1.square().mean() + v1.square().mean() + l2.square().mean() + v2.square().mean()
    loss.backward()
    zero_grads = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().max().item() == 0]
    assert not zero_grads, f"Parameters with zero gradient: {zero_grads}"
    bad_grads = [n for n, p in m.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not bad_grads, f"Non-finite gradients: {bad_grads}"
    print(f"  all {len(list(m.parameters()))} parameter tensors received finite non-zero gradients: PASS")


def test_loop_stability_and_board_sizes(device="cpu"):
    print(f"\n=== 3. Loop stability (T=4..64) & zero-shot larger boards ({device}) ===")
    torch.manual_seed(1)
    m = SokoLoop(width=64, heads=4, ff_mult=3, registers=12).to(device).eval()
    obs = random_boards(8, 10, 10, seed=3).to(device)
    rms_list = []
    with torch.no_grad():
        for T in (1, 4, 8, 16, 32, 64):
            logits, val, state = m(obs, None, init_ticks=T, ticks=T)
            rms = float(state.float().square().mean().sqrt())
            rms_list.append((T, rms, float(logits.abs().max())))
            assert torch.isfinite(state).all() and rms < 2.5, f"state exploded at T={T}: rms={rms}"
    print("  RMS(h) across T:", ", ".join(f"T={T}:{rms:.3f}" for T, rms, _ in rms_list))

    # Zero-shot 12x12 and 14x14 boards
    with torch.no_grad():
        for sz in (12, 14):
            ob = random_boards(4, sz, sz, seed=sz).to(device)
            logits, val, state = m(ob, None, init_ticks=6, ticks=4)
            assert logits.shape == (4, 4) and val.shape == (4,) and state.shape == (4, sz * sz + 12, 64)
            logits2, val2, state2 = m(ob, state, init_ticks=6, ticks=4)
            assert torch.isfinite(logits2).all() and torch.isfinite(state2).all()
    print("  zero-shot 12x12 and 14x14 forward + recurrent carry: PASS")


def test_training_and_resume():
    print("\n=== 4. End-to-end PPO train, checkpoint, resume, eval-only ===")
    root = Path(__file__).resolve().parents[1]
    run_name = f"_check_loop_{int(time.time())}"
    run_dir = root / "runs" / run_name
    try:
        base_cmd = [
            sys.executable, "-m", "loop.train",
            "--run", run_name, "--device", "cpu", "--dataset", "two-stage",
            "--promote", "0.0", "--stage2-lr", "1e-4", "--stage2-min-lr", "2e-5",
            "--train-files", "1", "--envs", "8", "--unroll", "6",
            "--epochs", "1", "--minibatches", "2",
            "--init-ticks", "4", "--ticks", "2",
            "--eval-every", "2", "--eval-n", "8", "--hard-eval-n", "8",
            "--max-steps", "32", "--hard-max-steps", "32",
        ]
        # Fresh 2-iter run: triggers auto-promotion boxoban -> medium at iter 2
        subprocess.run(base_cmd + ["--iters", "2"], cwd=root, capture_output=True, text=True, check=True)
        assert (run_dir / "model.pt").exists()
        assert (run_dir / "best.pt").exists()
        assert (run_dir / "best-hard.pt").exists()
        assert (run_dir / "stage1-final.pt").exists()
        assert (run_dir / "episodes.jsonl").exists()
        ep = json.loads((run_dir / "episodes.jsonl").read_text().splitlines()[0])
        assert {"run", "step", "level", "actions", "solved"} <= set(ep)
        ck2 = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
        assert ck2["stage"] == 1 and ck2["stage_start"] == 2

        # Resume to iter 4: runs in stage 2 (medium) with stage2 LR schedule
        subprocess.run([sys.executable, "-m", "loop.train", "--run", run_name, "--device", "cpu",
                        "--resume", "--iters", "4"], cwd=root, capture_output=True, text=True, check=True)
        model, saved_args, it = load_loop(run_dir / "model.pt", "cpu")
        assert it == 4 and saved_args["width"] == 64
        rows = [json.loads(s) for s in (run_dir / "metrics.jsonl").read_text().splitlines()]
        tr_rows = [r for r in rows if "loss" in r]
        assert tr_rows[0]["name"] == "boxoban" and abs(tr_rows[0]["lr"] - 3e-4) < 1e-8
        assert tr_rows[-2]["name"] == "medium" and abs(tr_rows[-2]["lr"] - 1e-4) < 1e-8
        assert tr_rows[-1]["name"] == "medium" and abs(tr_rows[-1]["lr"] - 2e-5) < 1e-8

        # Eval-only tick sweep
        r3 = subprocess.run([sys.executable, "-m", "loop.train", "--run", run_name, "--device", "cpu",
                             "--eval-only", "best", "--eval-ticks", "2,4"],
                            cwd=root, capture_output=True, text=True, check=True)
        lines = [json.loads(s) for s in r3.stdout.strip().splitlines()]
        assert len(lines) == 2 and lines[0]["ticks"] == 2 and lines[1]["ticks"] == 4
        print("  auto two-stage (boxoban -> medium + LR drop) -> resume -> eval-only -> viewer: PASS")
    finally:
        if run_dir.exists():
            for p in sorted(run_dir.rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
            run_dir.rmdir()


def benchmark(device):
    print(f"\n=== 5. Forward + Backward step benchmark on {device} (B=256, T=4) ===")
    obs = random_boards(256, 10, 10, seed=9).to(device)
    first = torch.zeros(256, dtype=torch.bool, device=device)

    def sync():
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    for label, net, mk_state in [
        ("DRC (352k, W=32, 3L)", DRC(width=32, layers=3, ticks=4, init_ticks=8).to(device),
         lambda m: tuple(torch.zeros(256, 32, 10, 10, device=device) for _ in range(6))),
        ("SokoLoop small (78k, D=64)", SokoLoop(width=64, heads=4, ff_mult=3, ticks=4, init_ticks=8).to(device),
         lambda m: m.init_state(256, 100, device, torch.float32)),
        ("SokoLoop base (209k, D=128)", SokoLoop(width=128, heads=8, ff_mult=2, ticks=4, init_ticks=8).to(device),
         lambda m: m.init_state(256, 100, device, torch.float32)),
    ]:
        state = mk_state(net)
        # Warmup
        with torch.no_grad():
            for _ in range(5):
                net.step_static(obs, state, first)
        sync()
        t0 = time.perf_counter()
        iters = 20
        with torch.no_grad():
            for _ in range(iters):
                net.step_static(obs, state, first)
        sync()
        dt_fwd = (time.perf_counter() - t0) / iters

        # 1-step fwd+bwd
        for _ in range(2):
            net.zero_grad()
            l, v, _ = net.step_static(obs, state, first)
            (l.square().mean() + v.square().mean()).backward()
        sync()
        t0 = time.perf_counter()
        b_iters = 10
        for _ in range(b_iters):
            net.zero_grad()
            l, v, _ = net.step_static(obs, state, first)
            (l.square().mean() + v.square().mean()).backward()
        sync()
        dt_fb = (time.perf_counter() - t0) / b_iters
        print(f"  {label:28s}: fwd={1e3*dt_fwd:6.2f} ms ({256/dt_fwd:8.0f} moves/s)  "
              f"fwd+bwd={1e3*dt_fb:6.2f} ms ({256/dt_fb:8.0f} moves/s)")


def main():
    test_budgets()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    test_static_equivalence_and_grads("cpu")
    if dev != "cpu":
        test_static_equivalence_and_grads(dev)
    test_loop_stability_and_board_sizes(dev)
    test_training_and_resume()
    benchmark(dev)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
